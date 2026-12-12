//! Mixed prefill/decode for the pinned SmolLM2 checkpoint on a single Metal GPU.
mod attention;
use self::attention::{Kernels, LayerKv};
use crate::{model::weights, *};
use anyhow::{Result, ensure};
use candle_core::{Device, Module, Tensor};
use candle_nn::{
    Embedding, Linear, RmsNorm, VarBuilder, embedding, linear_no_bias, ops::silu, rms_norm,
};
use std::{collections::BTreeMap, path::Path};

struct Layer {
    input: RmsNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    output: Linear,
    post: RmsNorm,
    gate: Linear,
    up: Linear,
    down: Linear,
    kv: LayerKv,
}
impl Layer {
    fn load(vb: VarBuilder, slots: usize, eps: f64) -> Result<Self> {
        let att = vb.pp("self_attn");
        let mlp = vb.pp("mlp");
        Ok(Self {
            input: rms_norm(576, eps, vb.pp("input_layernorm"))?,
            q: linear_no_bias(576, 576, att.pp("q_proj"))?,
            k: linear_no_bias(576, 192, att.pp("k_proj"))?,
            v: linear_no_bias(576, 192, att.pp("v_proj"))?,
            output: linear_no_bias(576, 576, att.pp("o_proj"))?,
            post: rms_norm(576, eps, vb.pp("post_attention_layernorm"))?,
            gate: linear_no_bias(576, 1536, mlp.pp("gate_proj"))?,
            up: linear_no_bias(576, 1536, mlp.pp("up_proj"))?,
            down: linear_no_bias(1536, 576, mlp.pp("down_proj"))?,
            kv: LayerKv::new(slots, vb.device())?,
        })
    }
}
pub struct PagedBackend {
    device: Device,
    embedding: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    kernels: Kernels,
    page_size: usize,
    page_count: usize,
    context_limit: usize,
    completion: Option<BatchCompletion>,
}
impl PagedBackend {
    pub fn load(dir: &Path, device: Device, page_size: usize, page_count: usize) -> Result<Self> {
        let slots = page_size
            .checked_mul(page_count)
            .ok_or_else(|| anyhow::anyhow!("KV size overflow"))?;
        ensure!(
            slots > 0 && slots <= u32::MAX as usize / 192,
            "invalid KV capacity"
        );
        let (cfg, vb) = weights(dir, &device)?;
        ensure!(
            cfg.rope_theta == 100000.0
                && cfg.intermediate_size == 1536
                && cfg.rope_scaling.is_none(),
            "unsupported checkpoint geometry"
        );
        let vb = vb.pp("model");
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| Layer::load(vb.pp(format!("layers.{i}")), slots, cfg.rms_norm_eps))
            .collect::<Result<_>>()?;
        let backend = Self {
            embedding: embedding(cfg.vocab_size, 576, vb.pp("embed_tokens"))?,
            layers,
            norm: rms_norm(576, cfg.rms_norm_eps, vb.pp("norm"))?,
            kernels: Kernels::new(&device)?,
            context_limit: cfg.max_position_embeddings,
            device,
            page_size,
            page_count,
            completion: None,
        };
        model::finish_loading(&backend.device)?;
        Ok(backend)
    }
    fn forward(&self, plan: &BatchPlan) -> Result<BatchCompletion> {
        let mut inputs = Vec::new();
        let mut rows = Vec::new();
        let mut tables = Vec::new();
        let mut sampling = Vec::new();
        for item in &plan.items {
            ensure!(
                !item.inputs.is_empty()
                    && item.positions.len() == item.inputs.len()
                    && item.slots.len() == item.inputs.len(),
                "invalid packed input"
            );
            ensure!(
                item.positions.end <= self.context_limit
                    && item.blocks.len() >= item.positions.end.div_ceil(self.page_size),
                "invalid block table"
            );
            let base = u32::try_from(tables.len())?;
            for block in &item.blocks {
                ensure!(block.0 < self.page_count, "invalid block ID");
                tables.push(block.0 as u32);
            }
            for (pos, &(block, offset)) in item.positions.clone().zip(&item.slots) {
                ensure!(
                    block == item.blocks[pos / self.page_size] && offset == pos % self.page_size,
                    "invalid write slot"
                );
                rows.extend([pos as u32, base, (block.0 * self.page_size + offset) as u32]);
            }
            inputs.extend_from_slice(&item.inputs);
            if item.sample {
                sampling.push((item.request, u32::try_from(inputs.len() - 1)?));
            }
        }
        let rows = Tensor::new(rows.as_slice(), &self.device)?;
        let tables = Tensor::new(tables.as_slice(), &self.device)?;
        let mut x = self
            .embedding
            .forward(&Tensor::new(inputs.as_slice(), &self.device)?)?;
        for layer in &self.layers {
            let n = layer.input.forward(&x)?;
            let q = layer.q.forward(&n)?;
            let k = layer.k.forward(&n)?;
            let v = layer.v.forward(&n)?;
            let a = self.kernels.forward(
                [&q, &k, &v],
                &layer.kv,
                &rows,
                &tables,
                self.page_size as u32,
            )?;
            x = (x + layer.output.forward(&a)?)?;
            let n = layer.post.forward(&x)?;
            let hidden = (silu(&layer.gate.forward(&n)?)? * layer.up.forward(&n)?)?;
            x = (x + layer.down.forward(&hidden)?)?;
        }
        let mut samples = BTreeMap::new();
        if !sampling.is_empty() {
            let ids: Vec<_> = sampling.iter().map(|(_, row)| *row).collect();
            let selected = x.index_select(&Tensor::new(ids.as_slice(), &self.device)?, 0)?;
            let logits = self
                .norm
                .forward(&selected)?
                .matmul(&self.embedding.embeddings().t()?)?;
            let tokens = logits.argmax(1)?.to_vec1::<u32>()?;
            samples.extend(sampling.into_iter().map(|(req, _)| req).zip(tokens));
        }
        self.device.synchronize()?;
        Ok(BatchCompletion {
            batch: plan.id,
            samples,
        })
    }
}
impl ModelBackend for PagedBackend {
    fn supports_prefix_reuse(&self) -> bool {
        true
    }
    fn eos(&self) -> u32 {
        0
    }
    fn validate_request(&self, spec: &RequestSpec) -> Result<(), Error> {
        if spec
            .prompt
            .iter()
            .any(|&id| id as usize >= self.embedding.embeddings().dims()[0])
        {
            Err(Error::InvalidRequest)
        } else {
            Ok(())
        }
    }
    fn validate_config(&self, c: &EngineConfig) -> Result<(), Error> {
        if c.page_size != self.page_size
            || c.page_count != self.page_count
            || c.context_limit > self.context_limit
        {
            Err(Error::InvalidConfig)
        } else {
            Ok(())
        }
    }
    fn submit(&mut self, plan: &BatchPlan) -> Result<(), Error> {
        self.completion = Some(
            self.forward(plan)
                .map_err(|e| Error::DeviceFailure(e.to_string()))?,
        );
        Ok(())
    }
    fn completion(&self) -> Option<BatchCompletion> {
        self.completion.clone()
    }
    fn forget(&mut self, _: RequestId) {}
    fn release(&mut self) {
        self.completion = None;
    }
    fn synchronize_device(&self) -> Result<(), Error> {
        self.device
            .synchronize()
            .map_err(|e| Error::DeviceFailure(e.to_string()))
    }
}
