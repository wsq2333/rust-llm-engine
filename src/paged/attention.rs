use anyhow::{Result, anyhow, ensure};
use candle_core::{DType, Device, MetalDevice, Storage, Tensor};
use metal::{ComputeCommandEncoderRef, ComputePipelineState, MTLSize};

pub(super) struct Kernels {
    metal: MetalDevice,
    scatter: ComputePipelineState,
    attend: ComputePipelineState,
}
pub(super) struct LayerKv {
    keys: Tensor,
    values: Tensor,
}
impl LayerKv {
    pub fn new(slots: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            keys: Tensor::zeros((slots, 192), DType::F32, device)?,
            values: Tensor::zeros((slots, 192), DType::F32, device)?,
        })
    }
}
fn bind(encoder: &ComputeCommandEncoderRef, index: u64, tensor: &Tensor) -> Result<()> {
    let (storage, layout) = tensor.storage_and_layout();
    let Storage::Metal(storage) = &*storage else {
        anyhow::bail!("expected a Metal buffer")
    };
    ensure!(
        layout.is_contiguous(),
        "expected contiguous projection or metadata"
    );
    encoder.set_buffer(
        index,
        Some(storage.buffer()),
        (layout.start_offset() * tensor.dtype().size_in_bytes()) as u64,
    );
    Ok(())
}
fn dispatch(encoder: &ComputeCommandEncoderRef, pipeline: &ComputePipelineState, count: usize) {
    encoder.set_compute_pipeline_state(pipeline);
    encoder.dispatch_threads(
        MTLSize::new(count as u64, 1, 1),
        MTLSize::new(pipeline.thread_execution_width(), 1, 1),
    );
    encoder.end_encoding();
}

impl Kernels {
    pub fn new(device: &Device) -> Result<Self> {
        let metal = device.as_metal_device()?.clone();
        let lib = metal
            .new_library_with_source(
                include_str!("attention.metal"),
                &metal::CompileOptions::new(),
            )
            .map_err(|e| anyhow!(e))?;
        let pipeline = |name| -> Result<_> {
            let f = lib.get_function(name, None).map_err(|e| anyhow!(e))?;
            metal
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| anyhow!(e))
        };
        Ok(Self {
            scatter: pipeline("scatter_kv")?,
            attend: pipeline("paged_attention")?,
            metal,
        })
    }
    pub fn forward(
        &self,
        projections: [&Tensor; 3],
        kv: &LayerKv,
        rows: &Tensor,
        tables: &Tensor,
        page_size: u32,
    ) -> Result<Tensor> {
        let [q, k, v] = projections;
        let (n, width) = q.dims2()?;
        ensure!(
            width == 576 && k.dims() == [n, 192] && v.dims() == [n, 192],
            "invalid packed projection"
        );
        let out = Tensor::zeros((n, width), DType::F32, q.device())?;
        let command = self.metal.command_buffer()?;
        let scatter = command.new_compute_command_encoder();
        scatter.set_label("SmolLM2 scatter packed KV");
        for (i, t) in [k, v, &kv.keys, &kv.values, rows].into_iter().enumerate() {
            bind(scatter, i as u64, t)?;
        }
        dispatch(scatter, &self.scatter, n * 192);
        let attend = command.new_compute_command_encoder();
        attend.set_label("SmolLM2 paged causal attention");
        for (i, t) in [q, &kv.keys, &kv.values, rows, tables]
            .into_iter()
            .enumerate()
        {
            bind(attend, i as u64, t)?;
        }
        attend.set_bytes(5, 4, (&page_size as *const u32).cast());
        bind(attend, 6, &out)?;
        dispatch(attend, &self.attend, n * 9);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires Metal device"]
    fn cross_page_reads_and_causal_mask() -> Result<()> {
        let d = Device::new_metal(0)?;
        let kernel = Kernels::new(&d)?;
        let kv = LayerKv::new(8, &d)?;
        // At size two, pages 3 and 0 make logical slots 0,1,2 physical slots 6,7,0.
        let rows = Tensor::new(&[0u32, 0, 6, 1, 0, 7, 2, 0, 0][..], &d)?;
        let tables = Tensor::new(&[3u32, 0][..], &d)?;
        let q = Tensor::zeros((3, 576), DType::F32, &d)?;
        let k = Tensor::zeros((3, 192), DType::F32, &d)?;
        let v = Tensor::from_vec(
            [1., 3., 8.]
                .into_iter()
                .flat_map(|v: f32| std::iter::repeat_n(v, 192))
                .collect(),
            (3, 192),
            &d,
        )?;
        let out = kernel
            .forward([&q, &k, &v], &kv, &rows, &tables, 2)?
            .to_vec2::<f32>()?;
        for (row, mean) in out.iter().zip([1., 2., 4.]) {
            assert!(row.iter().all(|x| (*x - mean).abs() < 1e-5));
        }
        Ok(())
    }
}
