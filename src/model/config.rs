//! Strongly-typed view over CSM's HF `config.json`.
//! Only includes fields the inference code actually reads.

use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;

#[derive(Debug, Deserialize, Clone)]
pub struct CsmConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub rope_scaling: RopeScaling,

    pub text_vocab_size: usize,
    pub vocab_size: usize, // per-codebook vocab (2051)
    pub num_codebooks: usize,
    pub tie_codebooks_embeddings: bool,

    pub bos_token_id: u32,
    pub pad_token_id: u32,
    pub audio_token_id: u32,
    pub audio_eos_token_id: u32,
    pub codebook_eos_token_id: u32,
    pub codebook_pad_token_id: u32,

    #[serde(rename = "depth_decoder_config")]
    pub depth: DepthConfig,

    #[serde(rename = "codec_config")]
    pub codec: CodecConfig,
}

#[derive(Debug, Deserialize, Clone)]
pub struct RopeScaling {
    pub factor: f32,
    pub high_freq_factor: f32,
    pub low_freq_factor: f32,
    pub original_max_position_embeddings: usize,
    pub rope_type: String,
}

#[derive(Debug, Deserialize, Clone)]
pub struct DepthConfig {
    pub backbone_hidden_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub num_codebooks: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    pub rope_scaling: RopeScaling,
}

#[derive(Debug, Deserialize, Clone)]
pub struct CodecConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_quantizers: usize,
    pub num_semantic_quantizers: usize,
    pub codebook_size: usize,
    pub codebook_dim: usize,
    pub frame_rate: f32,
    pub sampling_rate: u32,
    pub upsampling_ratios: Vec<usize>,
    pub kernel_size: usize,
    pub last_kernel_size: usize,
    pub residual_kernel_size: usize,
    pub num_filters: usize,
    pub num_residual_layers: usize,
    pub dilation_growth_rate: usize,
    pub use_causal_conv: bool,
    pub rope_theta: f32,
    pub sliding_window: usize,
}

impl CsmConfig {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("read {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&raw).context("parse config.json")?;
        Ok(cfg)
    }
}
