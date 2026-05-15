//! HTTP layer. Mirrors the contract from main.go: POST /v1/tts → audio/wav.

use std::sync::Arc;

use anyhow::Result;
use axum::{
    Json, Router,
    extract::State,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::post,
};
use serde::Deserialize;
use tokio::net::TcpListener;

use crate::audio;
use crate::model::{Engine, GenerateOptions};

#[derive(Deserialize)]
struct TtsRequest {
    text: String,
    #[serde(default)]
    speaker: u32,
}

pub async fn serve(engine: Arc<Engine>, bind: &str) -> Result<()> {
    let app = Router::new()
        .route("/v1/tts", post(handle_tts))
        .route("/healthz", axum::routing::get(|| async { "ok" }))
        .with_state(engine);

    let listener = TcpListener::bind(bind).await?;
    tracing::info!(addr = %listener.local_addr()?, "listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn handle_tts(
    State(engine): State<Arc<Engine>>,
    Json(req): Json<TtsRequest>,
) -> Response {
    let sample_rate = engine.sample_rate();
    // Inference is CPU/GPU-bound and synchronous from tokio's perspective;
    // run it on the blocking pool so the reactor thread stays free.
    let result = tokio::task::spawn_blocking(move || {
        engine.generate(
            &req.text,
            GenerateOptions {
                speaker: req.speaker,
                ..Default::default()
            },
        )
    })
    .await;

    match result {
        Ok(Ok(pcm)) => match audio::encode_wav(&pcm, sample_rate) {
            Ok(bytes) => ([(header::CONTENT_TYPE, "audio/wav")], bytes).into_response(),
            Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, format!("wav encode: {e}")),
        },
        Ok(Err(e)) => {
            tracing::error!(error = ?e, "inference failed");
            err(StatusCode::INTERNAL_SERVER_ERROR, format!("inference: {e}"))
        }
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, format!("task: {e}")),
    }
}

fn err(code: StatusCode, msg: String) -> Response {
    (code, msg).into_response()
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
    tracing::info!("shutdown requested");
}
