//! Contiguous, single-sequence FP32 reference backend.
use crate::{BatchCompletion, BatchPlan, EngineConfig, Error, ModelBackend, RequestId};
use anyhow::{Context, Result, anyhow, ensure};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::llama::{Cache, Config, Llama, LlamaConfig, LlamaEosToks};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};
use tokenizers::Tokenizer;

pub const SNAPSHOT: &str = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2";

// Byte digests for the assets consumed from SNAPSHOT. Parse the verified buffer
// directly so a path replacement cannot change the bytes after verification.
const CONFIG: (&str, &str) = (
    "config.json",
    "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
);
const TOKENIZER: (&str, &str) = (
    "tokenizer.json",
    "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
);
const WEIGHTS: (&str, &str) = (
    "model.safetensors",
    "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
);

fn asset(dir: &Path, (file, expected): (&str, &str)) -> Result<Vec<u8>> {
    let bytes =
        fs::read(dir.join(file)).with_context(|| format!("reading {file} for {SNAPSHOT}"))?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == expected,
        "{file} SHA-256 mismatch for SmolLM2 revision {SNAPSHOT}"
    );
    Ok(bytes)
}

pub fn tokenizer(dir: &Path) -> Result<Tokenizer> {
    Tokenizer::from_bytes(asset(dir, TOKENIZER)?).map_err(|e| anyhow!("{e}"))
}

pub(crate) fn finish_loading(device: &Device) -> Result<()> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if device.is_metal() {
        device.as_metal_device()?.synchronize_checked()?;
        return Ok(());
    }
    device.synchronize()?;
    Ok(())
}

pub(crate) fn weights(dir: &Path, device: &Device) -> Result<(Config, VarBuilder<'static>)> {
    let cfg: LlamaConfig = serde_json::from_slice(&asset(dir, CONFIG)?)?;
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
    let vb = VarBuilder::from_buffered_safetensors(asset(dir, WEIGHTS)?, DType::F32, device)?;
    Ok((cfg, vb))
}
pub struct ContiguousBackend {
    model: Llama,
    config: Config,
    device: Device,
    cache: Option<(RequestId, Cache)>,
    completion: Option<BatchCompletion>,
    #[cfg(test)]
    last_logits: Option<Tensor>,
}
impl ContiguousBackend {
    pub fn load(dir: &Path, device: Device) -> Result<Self> {
        // Keep global Candle settings under the caller's control.
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            ensure!(
                !candle_core::cuda::gemm_reduced_precision_f32(),
                "contiguous CUDA reference requires full FP32 GEMM"
            );
        }
        let (config, vb) = weights(dir, &device)?;
        let model = Llama::load(vb, &config)?;
        finish_loading(&device)?;
        Ok(Self {
            model,
            config,
            device,
            cache: None,
            completion: None,
            #[cfg(test)]
            last_logits: None,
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
            ensure!(self.cache.is_none(), "previous contiguous KV still owned");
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
        ensure!(
            logits.device().same_device(&self.device) && logits.dtype() == DType::F32,
            "expected FP32 logits on {:?}, got {:?} on {:?}",
            self.device.location(),
            logits.dtype(),
            logits.device().location()
        );
        let mut samples = BTreeMap::new();
        if item.sample {
            #[cfg(test)]
            {
                self.last_logits = Some(logits.clone());
            }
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
            #[cfg(test)]
            {
                self.last_logits = None;
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changed_snapshot_files_are_rejected() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("snapshot-check-{}", std::process::id()));
        fs::create_dir(&dir)?;
        for entry in [CONFIG, TOKENIZER, WEIGHTS] {
            fs::write(dir.join(entry.0), b"wrong revision")?;
            let message = asset(&dir, entry).unwrap_err().to_string();
            assert!(message.contains(entry.0) && message.contains(SNAPSHOT));
            fs::remove_file(dir.join(entry.0))?;
        }
        fs::remove_dir(dir)?;
        Ok(())
    }
}

#[cfg(test)]
mod boundaries;

#[cfg(test)]
mod lifecycle;
