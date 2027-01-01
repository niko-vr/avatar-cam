//! ONNX Runtime loading helpers.

use anyhow::{Context, Result, anyhow};
use ort::environment::Environment;
use ort::session::Session;
use std::path::Path;

/// File name of the bundled ONNX Runtime shared library.
pub fn runtime_library_name() -> &'static str {
    if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

/// Load the ONNX Runtime library from `lib` and create the shared environment.
pub fn init_runtime(lib: &Path) -> Result<Environment> {
    let builder = ort::environment::init_from(lib)
        .map_err(|e| anyhow!("load onnxruntime from {}: {e}", lib.display()))?;
    builder
        .with_name("avatar-cam")
        .build()
        .map_err(|e| anyhow!("init onnxruntime environment: {e}"))
}

/// Create an inference session for a model file.
pub fn load_session(env: &Environment, path: &Path, threads: usize) -> Result<Session> {
    let builder = Session::builder(env)
        .map_err(|e| anyhow!("create session builder: {e}"))?
        .with_intra_threads(threads.max(1))
        .map_err(|e| anyhow!("set intra threads: {e}"))?;
    // Idle workers must sleep instead of burning CPU between frames.
    let mut builder = builder
        .with_config_entry("session.intra_op.allow_spinning", "0")
        .map_err(|e| anyhow!("disable spinning: {e}"))?;
    builder
        .commit_from_file(path)
        .with_context(|| format!("load ONNX model {}", path.display()))
}
