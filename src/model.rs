//! Contiguous, single-sequence FP32 reference backend.
use crate::{BatchCompletion, BatchPlan, EngineConfig, Error, ModelBackend, RequestId};
use anyhow::{Result, anyhow, ensure};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::llama::{Cache, Config, Llama, LlamaConfig, LlamaEosToks};
use std::{collections::BTreeMap, fs, path::Path};
use tokenizers::Tokenizer;

pub const SNAPSHOT: &str = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2";

pub fn tokenizer(dir: &Path) -> Result<Tokenizer> {
    Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!("{e}"))
}
pub(crate) fn weights(dir: &Path, device: &Device) -> Result<(Config, VarBuilder<'static>)> {
    let cfg: LlamaConfig = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
    let cfg = cfg.into_config(false);
    ensure!(
        cfg.hidden_size == 576
            && cfg.num_attention_heads == 9
            && cfg.num_key_value_heads == 3
            && cfg.num_hidden_layers == 30
            && cfg.tie_word_embeddings
            && matches!(cfg.eos_token_id, Some(LlamaEosToks::Single(0))),
        "expected the pinned SmolLM2-135M snapshot"
    );
    let vb = VarBuilder::from_buffered_safetensors(
        fs::read(dir.join("model.safetensors"))?,
        DType::F32,
        device,
    )?;
    Ok((cfg, vb))
}
pub struct ContiguousBackend {
    model: Llama,
    config: Config,
    device: Device,
    cache: Option<(RequestId, Cache)>,
    completion: Option<BatchCompletion>,
}
impl ContiguousBackend {
    pub fn load(dir: &Path, device: Device) -> Result<Self> {
        let (config, vb) = weights(dir, &device)?;
        let model = Llama::load(vb, &config)?;
        Ok(Self {
            model,
            config,
            device,
            cache: None,
            completion: None,
        })
    }
    pub fn config(&self) -> EngineConfig {
        let limit = self.config.max_position_embeddings;
        EngineConfig {
            context_limit: limit,
            token_budget: limit,
            running_limit: 1,
            waiting_limit: 8,
            output_capacity: 8,
            page_size: 16,
            page_count: limit.div_ceil(16),
        }
    }
    fn forward(&mut self, plan: &BatchPlan) -> Result<BatchCompletion> {
        let [item] = plan.items.as_slice() else {
            anyhow::bail!("expected one sequence");
        };
        if item.positions.start == 0 {
            self.cache = Some((
                item.request,
                Cache::new(true, DType::F32, &self.config, &self.device)?,
            ));
        }
        let (owner, cache) = self
            .cache
            .as_mut()
            .ok_or_else(|| anyhow!("missing contiguous KV"))?;
        ensure!(*owner == item.request, "contiguous KV owner mismatch");
        let input = Tensor::new(item.inputs.as_slice(), &self.device)?.unsqueeze(0)?;
        let logits = self.model.forward(&input, item.positions.start, cache)?;
        let mut samples = BTreeMap::new();
        if item.sample {
            samples.insert(item.request, logits.argmax(1)?.to_vec1::<u32>()?[0]);
        }
        self.device.synchronize()?;
        Ok(BatchCompletion {
            batch: plan.id,
            samples,
        })
    }
}
impl ModelBackend for ContiguousBackend {
    fn eos(&self) -> u32 {
        0
    }
    fn validate_request(&self, spec: &crate::RequestSpec) -> Result<(), Error> {
        if spec
            .prompt
            .iter()
            .any(|&id| id as usize >= self.config.vocab_size)
        {
            Err(Error::InvalidRequest)
        } else {
            Ok(())
        }
    }
    fn validate_config(&self, c: &EngineConfig) -> Result<(), Error> {
        if c.running_limit != 1
            || c.context_limit > self.config.max_position_embeddings
            || c.token_budget < c.context_limit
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
    fn forget(&mut self, id: RequestId) {
        if self.cache.as_ref().is_some_and(|(owner, _)| *owner == id) {
            self.cache = None;
        }
    }
    fn completion(&self) -> Option<BatchCompletion> {
        self.completion.clone()
    }
    fn release(&mut self) {
        self.completion = None;
    }
    fn synchronize_device(&self) -> Result<(), Error> {
        self.device
            .synchronize()
            .map_err(|e| Error::DeviceFailure(e.to_string()))
    }
}
