#![cfg(feature = "model")]
use rust_llm_engine::device::DeviceSpec;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_tensor_probe() -> anyhow::Result<()> {
    let device = DeviceSpec::Cuda(0).resolve()?;
    let output = candle_core::Tensor::new(&[2.0f32, 3.0], &device)?.sqr()?;
    assert!(output.device().same_device(&device));
    assert_eq!(output.to_vec1::<f32>()?, [4., 9.]);
    device.synchronize()?;
    println!("M6_PROBE cuda:0");
    Ok(())
}

#[test]
fn device_syntax_and_defaults() {
    for input in ["cpu", "cuda:0", "cuda:1", "metal:0"] {
        assert_eq!(input.parse::<DeviceSpec>().unwrap().to_string(), input);
    }
    for input in [
        "",
        "cpu:0",
        "cuda",
        "cuda:",
        "cuda:-1",
        "metal:+1",
        "gpu:0",
        "cuda:1:0",
        "cuda:18446744073709551616",
    ] {
        assert!(input.parse::<DeviceSpec>().is_err(), "{input}");
    }
    let default = DeviceSpec::default_for_build();
    match (cfg!(feature = "cuda"), cfg!(feature = "metal")) {
        (true, true) => assert!(default.is_err()),
        (true, false) => assert_eq!(default.unwrap(), DeviceSpec::Cuda(0)),
        (false, true) => assert_eq!(default.unwrap(), DeviceSpec::Metal(0)),
        _ => assert_eq!(default.unwrap(), DeviceSpec::Cpu),
    }
    assert!(DeviceSpec::Cpu.resolve().unwrap().is_cpu());
}

#[cfg(not(feature = "cuda"))]
#[test]
fn unavailable_cuda_fails_before_loading_assets() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_generate"))
        .args(["--device", "cuda:0", "missing", "prompt", "8"])
        .output()
        .unwrap();
    assert!(!out.status.success() && out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("cuda:0 is unsupported"));
}
