//! Single-binary CSM TTS server.
//!
//! Loads a Sesame CSM checkpoint once at startup (mmap'd safetensors),
//! pins it on GPU (or CPU), and serves `/v1/tts`. Replaces the Go gateway
//! + Python worker pair with one process and no Python runtime.

mod audio;
mod model;
mod server;
mod tokenizer;

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use clap::Parser;
use tracing_subscriber::EnvFilter;

use crate::model::Engine;

#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    /// Directory containing config.json, tokenizer.json, and model-*.safetensors.
    #[arg(long, env = "CSM_MODEL_DIR", default_value = "models/sesame_csm_merged")]
    model_dir: PathBuf,

    /// Bind address for the HTTP server.
    #[arg(long, env = "CSM_BIND", default_value = "0.0.0.0:8080")]
    bind: String,

    /// Force CPU even if CUDA/Metal feature is compiled in.
    #[arg(long)]
    cpu: bool,

    /// Load the model, log diagnostics, and exit. For validating the
    /// checkpoint can be loaded without starting the HTTP server.
    #[arg(long)]
    smoke: bool,
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .init();

    let args = Args::parse();
    tracing::info!(model_dir = %args.model_dir.display(), bind = %args.bind, "starting csm-tts");

    let t0 = std::time::Instant::now();
    let engine = Engine::load(&args.model_dir, args.cpu)?;
    tracing::info!(elapsed_ms = t0.elapsed().as_millis() as u64, sample_rate = engine.sample_rate(), "model loaded");

    if args.smoke {
        tracing::info!("smoke: exercising forward passes…");
        let t1 = std::time::Instant::now();
        match engine.smoke_forward() {
            Ok(lines) => {
                for line in lines {
                    tracing::info!("{line}");
                }
                tracing::info!(elapsed_ms = t1.elapsed().as_millis() as u64, "smoke ok");
            }
            Err(e) => {
                tracing::error!(error = ?e, "smoke FAILED");
                return Err(e);
            }
        }
        return Ok(());
    }

    let engine = Arc::new(engine);
    server::serve(engine, &args.bind).await
}
