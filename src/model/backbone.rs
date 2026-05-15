//! CSM backbone: Llama3-style decoder.
//!
//! Verified against the checkpoint shapes:
//!   embed_text_tokens.weight                          [128256, 2048]
//!   backbone_model.layers.{0..15}.input_layernorm     [2048]
//!   backbone_model.layers.{0..15}.self_attn.q_proj    [2048, 2048]   (32 heads × 64)
//!   backbone_model.layers.{0..15}.self_attn.k_proj    [ 512, 2048]   ( 8 heads × 64) GQA
//!   backbone_model.layers.{0..15}.self_attn.v_proj    [ 512, 2048]
//!   backbone_model.layers.{0..15}.self_attn.o_proj    [2048, 2048]
//!   backbone_model.layers.{0..15}.mlp.{gate,up}_proj  [8192, 2048]   SwiGLU
//!   backbone_model.layers.{0..15}.mlp.down_proj       [2048, 8192]
//!   backbone_model.norm.weight                        [2048]
//!   lm_head.weight                                    [2051, 2048]   codebook-0 logits

use std::sync::Arc;

use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Module, Tensor};
use candle_nn::{Embedding, Linear, RmsNorm, VarBuilder};

use super::config::CsmConfig;

const COMPUTE_DTYPE: DType = DType::F32;

pub struct Backbone {
    embed_text: Embedding,
    /// Per-codebook embedding table, shared with the depth decoder.
    /// Stored as [num_codebooks * vocab_size, hidden_size].
    embed_codes: Tensor,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    lm_head: Linear,
    rope: Arc<RopeCache>,
    pub config: BackboneShape,
    pub device: Device,
}

#[derive(Clone, Debug)]
pub struct BackboneShape {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub num_codebooks: usize,
    pub codebook_vocab: usize,
    pub audio_eos_token_id: u32,
    pub rms_eps: f64,
}

/// Per-layer K/V tensors, grown one step at a time during decode.
pub struct KvCache {
    /// `layers[l] = Some((k, v))` once at least one token has been seen.
    layers: Vec<Option<(Tensor, Tensor)>>,
}

impl KvCache {
    pub fn len(&self) -> usize {
        self.layers
            .iter()
            .find_map(|l| l.as_ref().map(|(k, _)| k.dim(2).unwrap_or(0)))
            .unwrap_or(0)
    }
}

impl Backbone {
    pub fn load(vb: VarBuilder, cfg: &CsmConfig, device: &Device) -> Result<Self> {
        let shape = BackboneShape {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            num_codebooks: cfg.num_codebooks,
            codebook_vocab: cfg.vocab_size,
            audio_eos_token_id: cfg.audio_eos_token_id,
            rms_eps: cfg.rms_norm_eps,
        };

        // Top-level embeddings + heads (NOT under backbone_model. prefix).
        let embed_text = Embedding::new(
            vb.pp("embed_text_tokens")
                .get((cfg.text_vocab_size, cfg.hidden_size), "weight")?,
            cfg.hidden_size,
        );
        let embed_codes = vb.pp("depth_decoder.model.embed_tokens").get(
            (cfg.num_codebooks * cfg.vocab_size, cfg.hidden_size),
            "weight",
        )?;
        let lm_head_w = vb
            .pp("lm_head")
            .get((cfg.vocab_size, cfg.hidden_size), "weight")?;
        let lm_head = Linear::new(lm_head_w, None);

        let rope = Arc::new(RopeCache::llama3(
            cfg.head_dim,
            cfg.max_position_embeddings,
            cfg.rope_theta,
            &cfg.rope_scaling,
            device,
        )?);

        let bb = vb.pp("backbone_model");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(DecoderLayer::load(bb.pp(format!("layers.{i}")), &shape, rope.clone())?);
        }
        let norm = RmsNorm::new(bb.pp("norm").get(cfg.hidden_size, "weight")?, cfg.rms_norm_eps);

        Ok(Self {
            embed_text,
            embed_codes,
            layers,
            norm,
            lm_head,
            rope,
            config: shape,
            device: device.clone(),
        })
    }

    pub fn new_kv_cache(&self) -> KvCache {
        KvCache { layers: (0..self.layers.len()).map(|_| None).collect() }
    }

    /// Embed a single text token id → [hidden_size].
    pub fn embed_text(&self, token_id: u32) -> Result<Tensor> {
        let id = Tensor::new(&[token_id], &self.device)?;
        Ok(self.embed_text.forward(&id)?.squeeze(0)?)
    }

    /// Look up one row of the shared codebook embedding table.
    /// `id` is a [1] tensor holding (codebook_index * vocab_size + token_id).
    pub fn embed_codes_row(&self, id: &Tensor) -> Result<Tensor> {
        Ok(self.embed_codes.index_select(id, 0)?)
    }

    /// Embed an audio frame: sum the 32 codebook embeddings → [hidden_size].
    /// codes.len() must equal num_codebooks; each value is a codebook token id.
    pub fn embed_audio_frame(&self, codes: &[u32]) -> Result<Tensor> {
        debug_assert_eq!(codes.len(), self.config.num_codebooks);
        // Offset each codebook into the flattened [num_codebooks * vocab, hidden] table.
        let vocab = self.config.codebook_vocab as u32;
        let ids: Vec<u32> = codes
            .iter()
            .enumerate()
            .map(|(c, &t)| c as u32 * vocab + t)
            .collect();
        let ids = Tensor::from_vec(ids, (self.config.num_codebooks,), &self.device)?;
        let rows = self.embed_codes.index_select(&ids, 0)?; // [C, H]
        Ok(rows.sum(0)?)
    }

    /// Forward one step. `embeds` is [seq, hidden]; for streaming pass seq=1.
    /// Returns (hidden_last [hidden], logits_codebook0 [vocab]).
    pub fn step(&self, embeds: &Tensor, cache: &mut KvCache) -> Result<(Tensor, Tensor)> {
        // Add batch dim: [1, seq, hidden].
        let mut x = embeds.unsqueeze(0)?.to_dtype(COMPUTE_DTYPE)?;
        let pos_start = cache.len();
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x, pos_start, &mut cache.layers[i])?;
        }
        let x = self.norm.forward(&x)?;
        let last = x.i((0, x.dim(1)? - 1))?; // [hidden]
        let logits = self.lm_head.forward(&last.unsqueeze(0)?)?.squeeze(0)?;
        Ok((last, logits))
    }
}

// ─── Layer ────────────────────────────────────────────────────────────────────

pub(super) struct DecoderLayer {
    input_norm: RmsNorm,
    attn: Attention,
    post_norm: RmsNorm,
    mlp: Mlp,
}

impl DecoderLayer {
    pub(super) fn load(vb: VarBuilder, shape: &BackboneShape, rope: Arc<RopeCache>) -> Result<Self> {
        let h = shape.hidden_size;
        let input_norm = RmsNorm::new(vb.pp("input_layernorm").get(h, "weight")?, shape.rms_eps);
        let post_norm = RmsNorm::new(vb.pp("post_attention_layernorm").get(h, "weight")?, shape.rms_eps);
        let attn = Attention::load(vb.pp("self_attn"), shape, rope)?;
        let mlp = Mlp::load(vb.pp("mlp"), h, shape.intermediate_size)?;
        Ok(Self { input_norm, attn, post_norm, mlp })
    }

    pub(super) fn forward(&self, x: &Tensor, pos_start: usize, cache: &mut Option<(Tensor, Tensor)>) -> Result<Tensor> {
        let h = self.attn.forward(&self.input_norm.forward(x)?, pos_start, cache)?;
        let x = (x + h)?;
        let h = self.mlp.forward(&self.post_norm.forward(&x)?)?;
        Ok((x + h)?)
    }
}

pub(super) struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    rope: Arc<RopeCache>,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    fn load(vb: VarBuilder, shape: &BackboneShape, rope: Arc<RopeCache>) -> Result<Self> {
        let h = shape.hidden_size;
        let kv_dim = shape.num_kv_heads * shape.head_dim;
        let q = Linear::new(vb.pp("q_proj").get((h, h), "weight")?, None);
        let k = Linear::new(vb.pp("k_proj").get((kv_dim, h), "weight")?, None);
        let v = Linear::new(vb.pp("v_proj").get((kv_dim, h), "weight")?, None);
        let o = Linear::new(vb.pp("o_proj").get((h, h), "weight")?, None);
        Ok(Self {
            q, k, v, o, rope,
            n_heads: shape.num_heads,
            n_kv_heads: shape.num_kv_heads,
            head_dim: shape.head_dim,
        })
    }

    fn forward(&self, x: &Tensor, pos_start: usize, cache: &mut Option<(Tensor, Tensor)>) -> Result<Tensor> {
        let (bsz, seq, _) = x.dims3()?;

        // Project + reshape to [B, nH, S, D].
        let q = self.q.forward(x)?
            .reshape((bsz, seq, self.n_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self.k.forward(x)?
            .reshape((bsz, seq, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self.v.forward(x)?
            .reshape((bsz, seq, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        // RoPE on Q and K at the right positions.
        let q = self.rope.apply(&q, pos_start)?;
        let k = self.rope.apply(&k, pos_start)?;

        // Append to KV cache (concat along seq dim).
        let (k_full, v_full) = match cache.take() {
            Some((k_prev, v_prev)) => {
                let k = Tensor::cat(&[k_prev, k], 2)?;
                let v = Tensor::cat(&[v_prev, v], 2)?;
                (k, v)
            }
            None => (k, v),
        };
        *cache = Some((k_full.clone(), v_full.clone()));

        // Repeat KV for GQA: each KV head fanned out to (n_heads / n_kv_heads) Q heads.
        let groups = self.n_heads / self.n_kv_heads;
        let k = repeat_kv(&k_full, groups)?;
        let v = repeat_kv(&v_full, groups)?;

        // Scaled dot-product attention with causal mask (only need it during prefill).
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let attn = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        let attn = causal_mask(&attn, pos_start)?;
        let attn = candle_nn::ops::softmax_last_dim(&attn)?;
        let out = attn.matmul(&v.contiguous()?)?;

        let out = out.transpose(1, 2)?
            .reshape((bsz, seq, self.n_heads * self.head_dim))?;
        Ok(self.o.forward(&out)?)
    }
}

fn repeat_kv(x: &Tensor, n: usize) -> Result<Tensor> {
    if n == 1 {
        return Ok(x.clone());
    }
    let (b, h, s, d) = x.dims4()?;
    let x = x.unsqueeze(2)?.expand((b, h, n, s, d))?.contiguous()?;
    Ok(x.reshape((b, h * n, s, d))?)
}

fn causal_mask(attn: &Tensor, pos_start: usize) -> Result<Tensor> {
    let (_, _, q_len, k_len) = attn.dims4()?;
    if q_len == 1 {
        // Decode step: every cached key is in the past, no mask needed.
        return Ok(attn.clone());
    }
    let device = attn.device();
    let mut mask = vec![0f32; q_len * k_len];
    for i in 0..q_len {
        for j in 0..k_len {
            if j > pos_start + i {
                mask[i * k_len + j] = f32::NEG_INFINITY;
            }
        }
    }
    let mask = Tensor::from_vec(mask, (q_len, k_len), device)?
        .to_dtype(attn.dtype())?
        .broadcast_as(attn.shape())?;
    Ok((attn + mask)?)
}

pub(super) struct Mlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl Mlp {
    fn load(vb: VarBuilder, hidden: usize, inter: usize) -> Result<Self> {
        let gate = Linear::new(vb.pp("gate_proj").get((inter, hidden), "weight")?, None);
        let up = Linear::new(vb.pp("up_proj").get((inter, hidden), "weight")?, None);
        let down = Linear::new(vb.pp("down_proj").get((hidden, inter), "weight")?, None);
        Ok(Self { gate, up, down })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = candle_nn::ops::silu(&self.gate.forward(x)?)?;
        let u = self.up.forward(x)?;
        Ok(self.down.forward(&(g * u)?)?)
    }
}

// ─── RoPE with Llama3 scaling ─────────────────────────────────────────────────

pub struct RopeCache {
    cos: Tensor, // [max_pos, head_dim/2]
    sin: Tensor,
}

impl RopeCache {
    /// Vanilla RoPE (no Llama3 scaling). Used by the Mimi codec transformer.
    pub fn vanilla(head_dim: usize, max_pos: usize, theta: f32, device: &Device) -> Result<Self> {
        let half = head_dim / 2;
        let mut cos = vec![0f32; max_pos * half];
        let mut sin = vec![0f32; max_pos * half];
        for i in 0..half {
            let inv_freq = 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32);
            for p in 0..max_pos {
                let angle = p as f32 * inv_freq;
                cos[p * half + i] = angle.cos();
                sin[p * half + i] = angle.sin();
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (max_pos, half), device)?.to_dtype(COMPUTE_DTYPE)?,
            sin: Tensor::from_vec(sin, (max_pos, half), device)?.to_dtype(COMPUTE_DTYPE)?,
        })
    }

    pub fn llama3(
        head_dim: usize,
        max_pos: usize,
        theta: f32,
        scaling: &super::config::RopeScaling,
        device: &Device,
    ) -> Result<Self> {
        let half = head_dim / 2;
        let mut inv_freq = vec![0f32; half];
        for i in 0..half {
            inv_freq[i] = 1.0 / theta.powf(2.0 * i as f32 / head_dim as f32);
        }
        // Llama3 scaling.
        let old_ctx = scaling.original_max_position_embeddings as f32;
        let low_w = old_ctx / scaling.low_freq_factor;
        let high_w = old_ctx / scaling.high_freq_factor;
        for f in &mut inv_freq {
            let wavelen = 2.0 * std::f32::consts::PI / *f;
            if wavelen < high_w {
                // high freq → unchanged
            } else if wavelen > low_w {
                *f /= scaling.factor;
            } else {
                let smooth = (old_ctx / wavelen - scaling.low_freq_factor)
                    / (scaling.high_freq_factor - scaling.low_freq_factor);
                *f = (1.0 - smooth) * (*f / scaling.factor) + smooth * *f;
            }
        }
        let mut cos = vec![0f32; max_pos * half];
        let mut sin = vec![0f32; max_pos * half];
        for p in 0..max_pos {
            for i in 0..half {
                let angle = p as f32 * inv_freq[i];
                cos[p * half + i] = angle.cos();
                sin[p * half + i] = angle.sin();
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (max_pos, half), device)?.to_dtype(COMPUTE_DTYPE)?,
            sin: Tensor::from_vec(sin, (max_pos, half), device)?.to_dtype(COMPUTE_DTYPE)?,
        })
    }

    /// Apply to [B, H, S, D]. `pos_start` is the position of the first token in S.
    pub(super) fn apply(&self, x: &Tensor, pos_start: usize) -> Result<Tensor> {
        let (_b, _h, s, d) = x.dims4()?;
        let cos = self.cos.i(pos_start..pos_start + s)?
            .reshape((1, 1, s, d / 2))?
            .to_dtype(x.dtype())?;
        let sin = self.sin.i(pos_start..pos_start + s)?
            .reshape((1, 1, s, d / 2))?
            .to_dtype(x.dtype())?;
        // Llama-style: split last dim into halves, rotate.
        let x1 = x.narrow(3, 0, d / 2)?;
        let x2 = x.narrow(3, d / 2, d / 2)?;
        let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
        let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
        Tensor::cat(&[r1, r2], 3).context("rope cat")
    }
}
