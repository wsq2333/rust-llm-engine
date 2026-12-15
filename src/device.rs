//! Explicit device selection for the contiguous model. Never fall back to CPU.
use anyhow::{Context, Result, bail, ensure};
use candle_core::{Device, DeviceLocation};
use std::{fmt, str::FromStr};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceSpec {
    Cpu,
    Metal(usize),
    Cuda(usize),
}

impl FromStr for DeviceSpec {
    type Err = anyhow::Error;

    fn from_str(input: &str) -> Result<Self> {
        if input == "cpu" {
            return Ok(Self::Cpu);
        }
        let (kind, index) = input
            .split_once(':')
            .context("expected cpu, cuda:N or metal:N")?;
        ensure!(
            index.bytes().all(|c| c.is_ascii_digit()),
            "invalid device ordinal"
        );
        let index = index.parse().context("invalid device ordinal")?;
        match kind {
            "cuda" => Ok(Self::Cuda(index)),
            "metal" => Ok(Self::Metal(index)),
            _ => bail!("expected cpu, cuda:N or metal:N"),
        }
    }
}

impl fmt::Display for DeviceSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => write!(f, "cpu"),
            Self::Cuda(n) => write!(f, "cuda:{n}"),
            Self::Metal(n) => write!(f, "metal:{n}"),
        }
    }
}

impl DeviceSpec {
    pub fn default_for_build() -> Result<Self> {
        match (cfg!(feature = "cuda"), cfg!(feature = "metal")) {
            (false, false) => Ok(Self::Cpu),
            (true, false) => Ok(Self::Cuda(0)),
            (false, true) => Ok(Self::Metal(0)),
            (true, true) => bail!("multiple accelerators enabled, specify --device"),
        }
    }

    pub fn resolve(self) -> Result<Device> {
        match self {
            Self::Cpu => Ok(Device::Cpu),
            Self::Cuda(n) if cfg!(feature = "cuda") => {
                ensure!(i32::try_from(n).is_ok(), "invalid CUDA ordinal");
                let device =
                    Device::new_cuda(n).with_context(|| format!("cannot initialize {self}"))?;
                ensure!(
                    device.location() == DeviceLocation::Cuda { gpu_id: n },
                    "unexpected device for {self}"
                );
                Ok(device)
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal(n) => {
                // Candle indexes the device list directly. Its location is a
                // registry ID, which is distinct from the user-facing ordinal.
                ensure!(n < metal::Device::all().len(), "invalid Metal ordinal");
                Device::new_metal(n).with_context(|| format!("cannot initialize {self}"))
            }
            _ => bail!("{self} is unsupported by this build"),
        }
    }
}
