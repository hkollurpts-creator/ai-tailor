//! Machine learning model wrappers powered by ONNX Runtime (`ort`).

use std::sync::{Arc, OnceLock};

use anyhow::{anyhow, Result};
use ort::environment::Environment;

pub mod pose;
pub mod segmentation;

static ORT_ENV: OnceLock<Arc<Environment>> = OnceLock::new();

/// Returns the shared process-global ONNX Runtime `Environment`.
///
/// `ort` allows only one `Environment` per process, so both `SegmentationModel`
/// and `PoseModel` share this instance.
pub fn shared_ort_env() -> Result<&'static Arc<Environment>> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .build()
        .map_err(|e| anyhow!("failed to initialize ONNX Runtime: {e}"))?;
    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV.get().expect("ORT_ENV was just initialized"))
}
