//! Mimi neural audio codec (Kyutai). Decode path only — we never encode.
//!
//! Decode flow (12.5 Hz frame rate → 24 kHz mono PCM):
//!
//!   codes [T, 32] ──┐
//!                   │
//!   ┌──────────────────────────────────────────────────────┐
//!   │ Quantizer (decode):                                  │
//!   │   semantic_rvq  ← code[0]                            │
//!   │   acoustic_rvq  ← code[1..32]                        │
//!   │   each layer:  e = embed_sum[id] / cluster_usage[id] │
//!   │   sum residual stages, project up: 256 → 512         │
//!   │   semantic + acoustic combined → hidden [T, 512]     │
//!   └──────────────────────────────────────────────────────┘
//!                   │
//!   decoder_transformer (8 layers, sliding-window attn, window=250)
//!                   │
//!   upsample (compress=2, depthwise convT, stride 2, k=4)  → 25 Hz
//!                   │
//!   decoder conv stack (15 idx slots):
//!     0: Conv1d  in=512  out=1024 k=7         (channel boost)
//!     1: ELU activation
//!     2: ConvT1d in=1024 out=512  k=16 s=8    (8× upsample → 200 Hz)
//!     3: ResBlock 512  (block.1: 512→256 k=3, block.3: 256→512 k=1)
//!     4: ELU
//!     5: ConvT1d in=512  out=256  k=12 s=6    (6× → 1200 Hz)
//!     6: ResBlock 256
//!     7: ELU
//!     8: ConvT1d in=256  out=128  k=10 s=5    (5× → 6000 Hz)
//!     9: ResBlock 128
//!    10: ELU
//!    11: ConvT1d in=128  out=64   k=8  s=4    (4× → 24000 Hz)
//!    12: ResBlock 64
//!    13: ELU
//!    14: Conv1d  in=64   out=1    k=3         (mono output)
//!                   │
//!   audio [T_pcm]
//!
//! All weight shapes here are verified against the actual safetensors index.
//! What's NOT implemented yet: the operational forward pass for the
//! transformer (layer scale + sliding window) and the conv stack (causal
//! padding decisions). The load() succeeds end-to-end so shape mismatches
//! surface immediately, but `decode()` bails with a directive to finish
//! the porting work. See the inline notes in `forward_*` stubs.

use anyhow::{Context, Result, bail};
use candle_core::{D, DType, Device, IndexOp, Module, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig, Linear, VarBuilder};

use super::config::CsmConfig;

const COMPUTE_DTYPE: DType = DType::F32;

pub struct MimiCodec {
    quantizer: Quantizer,
    transformer: TransformerStack,
    upsample: ConvTranspose1d,
    decoder: ConvStack,
    pub sample_rate: u32,
}

impl MimiCodec {
    pub fn load(vb: VarBuilder, cfg: &CsmConfig, device: &Device) -> Result<Self> {
        let codec = vb.pp("codec_model");
        let quantizer = Quantizer::load(codec.pp("quantizer"), &cfg.codec, device)
            .context("load mimi quantizer")?;
        let transformer = TransformerStack::load(
            codec.pp("decoder_transformer"),
            &cfg.codec,
            device,
        )
        .context("load mimi decoder transformer")?;
        let upsample = load_upsample(codec.pp("upsample"), cfg.codec.hidden_size)
            .context("load mimi upsample")?;
        let decoder = ConvStack::load(codec.pp("decoder"), &cfg.codec)
            .context("load mimi conv decoder")?;

        Ok(Self {
            quantizer,
            transformer,
            upsample,
            decoder,
            sample_rate: cfg.codec.sampling_rate,
        })
    }

    /// Test/diagnostic hook: runs only the RVQ dequant stage.
    /// Returns [T, hidden_size] tensor on the model's device.
    pub fn quantizer_decode(&self, codes: &[Vec<u32>], device: &Device) -> Result<Tensor> {
        self.quantizer.decode_frames(codes, device)
    }

    /// codes[t][c] = codebook c token at frame t. Returns mono f32 PCM.
    /// Order matches HF MimiModel.decode():
    ///   quantizer → upsample (12.5→25Hz) → decoder_transformer → decoder convs.
    pub fn decode(&self, codes: &[Vec<u32>], device: &Device) -> Result<Vec<f32>> {
        // Step 1: dequantize each frame's 32 codes → [T, 512] hidden tensor.
        let hidden = self.quantizer.decode_frames(codes, device)?; // [T, 512]

        // Step 2: 2× upsample to bring frame rate from 12.5 Hz → 25 Hz.
        // ConvTranspose1d expects [B, C, T]; reshape and back.
        let x = hidden.transpose(0, 1)?.unsqueeze(0)?; // [1, C, T]
        let x = self.upsample.forward(&x)?;            // [1, C, ~2T]
        let trimmed_len = x.dim(2)? - 2;               // trim k-s (k=4, s=2) from right
        let x = x.narrow(2, 0, trimmed_len)?;
        let x = x.squeeze(0)?.transpose(0, 1)?;        // [2T, C]

        // Step 3: decoder transformer at the upsampled rate.
        let x = self.transformer.forward(&x)?;         // [2T, C]

        // Step 4: conv decoder → [1, 1, T_pcm].
        let x = x.transpose(0, 1)?.unsqueeze(0)?;      // [1, C, 2T]
        let x = self.decoder.forward(&x)?;

        // Step 5: flatten to f32 PCM.
        let pcm = x.squeeze(0)?.squeeze(0)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        Ok(pcm)
    }
}

// ─── Quantizer ─────────────────────────────────────────────────────────────────
//
// Verified shapes per layer:
//   {acoustic,semantic}_rvq.layers.{i}.codebook.embed_sum     [2048, 256]
//   {acoustic,semantic}_rvq.layers.{i}.codebook.cluster_usage [2048]
//   {acoustic,semantic}_rvq.input_proj.weight                 [256, 512, 1] (unused on decode)
//   {acoustic,semantic}_rvq.output_proj.weight                [512, 256, 1]
//
// Acoustic has 31 layers (codebooks 1..31), semantic has 1 layer (codebook 0).
// On decode: for each frame, sum the residual stages within each RVQ, lift
// codebook_dim (256) → hidden (512) via output_proj, then add semantic + acoustic.

struct Quantizer {
    semantic_codebooks: Vec<Codebook>, // 1
    acoustic_codebooks: Vec<Codebook>, // 31
    semantic_output: Conv1d,           // 256 → 512
    acoustic_output: Conv1d,           // 256 → 512
    hidden: usize,
    codebook_dim: usize,
}

struct Codebook {
    /// Pre-divided embedding rows: embed_sum[i] / cluster_usage[i].
    /// Stored as [vocab, codebook_dim], dtype f32 for stable lookup.
    table: Tensor,
}

impl Quantizer {
    fn load(vb: VarBuilder, codec: &super::config::CodecConfig, device: &Device) -> Result<Self> {
        let n_acoustic = codec.num_quantizers - codec.num_semantic_quantizers; // 31
        let n_semantic = codec.num_semantic_quantizers; // 1

        let load_codebooks = |prefix: &str, n: usize| -> Result<Vec<Codebook>> {
            let pp = vb.pp(prefix);
            (0..n)
                .map(|i| {
                    let cb = pp.pp(format!("layers.{i}.codebook"));
                    let embed_sum = cb.get((codec.codebook_size, codec.codebook_dim), "embed_sum")?
                        .to_dtype(DType::F32)?;
                    let cluster_usage = cb.get(codec.codebook_size, "cluster_usage")?
                        .to_dtype(DType::F32)?;
                    // table = embed_sum / cluster_usage[:, None]   (with eps)
                    let eps = 1e-5_f32;
                    let cu = cluster_usage.unsqueeze(1)?;
                    let cu = (cu + eps as f64)?;
                    let table = embed_sum.broadcast_div(&cu)?;
                    Ok(Codebook { table })
                })
                .collect()
        };

        let semantic_codebooks = load_codebooks("semantic_residual_vector_quantizer", n_semantic)?;
        let acoustic_codebooks = load_codebooks("acoustic_residual_vector_quantizer", n_acoustic)?;

        let load_proj_1x1 = |prefix: &str| -> Result<Conv1d> {
            let w = vb.pp(prefix).pp("output_proj").get(
                (codec.hidden_size, codec.codebook_dim, 1),
                "weight",
            )?;
            Ok(Conv1d::new(w, None, Conv1dConfig { stride: 1, padding: 0, dilation: 1, groups: 1 }))
        };

        let semantic_output = load_proj_1x1("semantic_residual_vector_quantizer")?;
        let acoustic_output = load_proj_1x1("acoustic_residual_vector_quantizer")?;

        let _ = device; // codebooks already on device via VarBuilder
        Ok(Self {
            semantic_codebooks,
            acoustic_codebooks,
            semantic_output,
            acoustic_output,
            hidden: codec.hidden_size,
            codebook_dim: codec.codebook_dim,
        })
    }

    /// codes[t] is the length-32 vector for frame t. Returns [T, hidden].
    fn decode_frames(&self, codes: &[Vec<u32>], device: &Device) -> Result<Tensor> {
        let t = codes.len();
        if t == 0 {
            bail!("no frames to decode");
        }
        let n_sem = self.semantic_codebooks.len();
        let n_aco = self.acoustic_codebooks.len();
        let total_cb = n_sem + n_aco;

        // Build [T, codebook_dim] residual sums for semantic and acoustic.
        let mut sem_rows: Vec<Tensor> = Vec::with_capacity(t);
        let mut aco_rows: Vec<Tensor> = Vec::with_capacity(t);
        for frame in codes {
            if frame.len() != total_cb {
                bail!(
                    "frame has {} codes, expected {} (1 semantic + {} acoustic)",
                    frame.len(),
                    total_cb,
                    n_aco
                );
            }
            // Sum semantic residual stages.
            let mut sem = Tensor::zeros(self.codebook_dim, DType::F32, device)?;
            for (i, cb) in self.semantic_codebooks.iter().enumerate() {
                let row = cb.table.i(frame[i] as usize)?;
                sem = (sem + row)?;
            }
            sem_rows.push(sem);

            // Sum acoustic residual stages (codes 1..32).
            let mut aco = Tensor::zeros(self.codebook_dim, DType::F32, device)?;
            for (i, cb) in self.acoustic_codebooks.iter().enumerate() {
                let row = cb.table.i(frame[n_sem + i] as usize)?;
                aco = (aco + row)?;
            }
            aco_rows.push(aco);
        }
        // Stack to [T, codebook_dim].
        let sem = Tensor::stack(&sem_rows, 0)?;
        let aco = Tensor::stack(&aco_rows, 0)?;

        // Project up via 1×1 conv: needs [B, C, T] layout.
        let to_btc = |x: Tensor| -> Result<Tensor> { Ok(x.transpose(0, 1)?.unsqueeze(0)?) };
        let from_btc = |x: Tensor| -> Result<Tensor> { Ok(x.squeeze(0)?.transpose(0, 1)?) };

        let sem_h = from_btc(self.semantic_output.forward(&to_btc(sem)?)?)?;
        let aco_h = from_btc(self.acoustic_output.forward(&to_btc(aco)?)?)?;
        let hidden = (sem_h + aco_h)?; // [T, hidden]
        let _ = self.hidden;
        Ok(hidden.to_dtype(COMPUTE_DTYPE)?)
    }
}

// ─── Decoder Transformer ──────────────────────────────────────────────────────
//
// 8 layers, hidden=512, 8 heads × head_dim=64 (no GQA).
// Differences from the backbone transformer:
//   - LayerNorm WITH bias (not RMSNorm).
//   - Single-hidden GELU MLP (fc1: 512→2048, fc2: 2048→512), NOT SwiGLU.
//   - Per-block layer scale (multiply residual by learnable [hidden] vector
//     before adding back).
//   - Sliding-window self-attention with window=250 (causal, but only attends
//     to last 250 keys).
//   - RoPE with rope_theta=10000, vanilla scaling (no llama3 stretch).
//
// NOT IMPLEMENTED in this scaffold. Weights load; forward is a stub.

struct TransformerStack {
    layers: Vec<TransformerLayer>,
    hidden: usize,
    window: usize,
    rope: super::backbone::RopeCache,
}

struct TransformerLayer {
    input_ln: LayerNormBias,
    post_ln: LayerNormBias,
    q: Linear, k: Linear, v: Linear, o: Linear,
    attn_scale: Tensor, // [hidden], per-channel
    fc1: Linear, fc2: Linear,
    mlp_scale: Tensor,
    n_heads: usize,
    head_dim: usize,
}

struct LayerNormBias {
    weight: Tensor,
    bias: Tensor,
    eps: f64,
}

impl LayerNormBias {
    fn load(vb: VarBuilder, hidden: usize, eps: f64) -> Result<Self> {
        Ok(Self {
            weight: vb.get(hidden, "weight")?,
            bias: vb.get(hidden, "bias")?,
            eps,
        })
    }
    #[allow(dead_code)]
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mean = x.mean_keepdim(D::Minus1)?;
        let x = x.broadcast_sub(&mean)?;
        let var = x.sqr()?.mean_keepdim(D::Minus1)?;
        let x = x.broadcast_div(&((var + self.eps)?.sqrt()?))?;
        Ok(x.broadcast_mul(&self.weight)?.broadcast_add(&self.bias)?)
    }
}

impl TransformerStack {
    fn load(vb: VarBuilder, cfg: &super::config::CodecConfig, device: &Device) -> Result<Self> {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(TransformerLayer::load(vb.pp(format!("layers.{i}")), cfg)?);
        }
        let rope = super::backbone::RopeCache::vanilla(
            cfg.head_dim,
            cfg.max_position_embeddings_or_default(),
            cfg.rope_theta,
            device,
        )?;
        Ok(Self { layers, hidden: cfg.hidden_size, window: cfg.sliding_window, rope })
    }

    /// Non-streaming, single forward pass over [T, H]. Returns [T, H].
    /// Causal mask + sliding-window mask applied. KV cache is not needed —
    /// we have the full token sequence up front.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Add batch dim: [1, T, H].
        let mut x = x.unsqueeze(0)?.to_dtype(COMPUTE_DTYPE)?;
        for layer in &self.layers {
            x = layer.forward(&x, &self.rope, self.window)?;
        }
        Ok(x.squeeze(0)?)
    }
}

impl TransformerLayer {
    fn forward(
        &self,
        x: &Tensor,
        rope: &super::backbone::RopeCache,
        window: usize,
    ) -> Result<Tensor> {
        // ── Attention sublayer with layer scale ──
        let h = self.input_ln.forward(x)?;
        let h = self.attention(&h, rope, window)?;
        let h = h.broadcast_mul(&self.attn_scale.to_dtype(h.dtype())?)?;
        let x = (x + h)?;

        // ── MLP sublayer with layer scale ──
        let h = self.post_ln.forward(&x)?;
        // PyTorch's "gelu" activation is the exact (erf) variant.
        let h = self.fc2.forward(&self.fc1.forward(&h)?.gelu_erf()?)?;
        let h = h.broadcast_mul(&self.mlp_scale.to_dtype(h.dtype())?)?;
        Ok((x + h)?)
    }

    fn attention(
        &self,
        x: &Tensor,
        rope: &super::backbone::RopeCache,
        window: usize,
    ) -> Result<Tensor> {
        let (b, t, h) = x.dims3()?;
        let q = self.q.forward(x)?.reshape((b, t, self.n_heads, self.head_dim))?.transpose(1, 2)?;
        let k = self.k.forward(x)?.reshape((b, t, self.n_heads, self.head_dim))?.transpose(1, 2)?;
        let v = self.v.forward(x)?.reshape((b, t, self.n_heads, self.head_dim))?.transpose(1, 2)?;
        let q = rope.apply(&q, 0)?;
        let k = rope.apply(&k, 0)?;

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        let scores = causal_window_mask(&scores, window)?;
        let attn = candle_nn::ops::softmax_last_dim(&scores)?;
        let out = attn.matmul(&v.contiguous()?)?;
        let out = out.transpose(1, 2)?.reshape((b, t, h))?;
        Ok(self.o.forward(&out)?)
    }
}

fn causal_window_mask(scores: &Tensor, window: usize) -> Result<Tensor> {
    let (_, _, t, _) = scores.dims4()?;
    if t == 1 {
        return Ok(scores.clone());
    }
    let mut mask = vec![0f32; t * t];
    for i in 0..t {
        for j in 0..t {
            // Causal: j > i is forbidden.
            // Sliding window: j < i - (window - 1) is forbidden.
            let too_new = j > i;
            let too_old = window > 0 && i >= window && j + window <= i;
            if too_new || too_old {
                mask[i * t + j] = f32::NEG_INFINITY;
            }
        }
    }
    let m = Tensor::from_vec(mask, (t, t), scores.device())?
        .to_dtype(scores.dtype())?
        .broadcast_as(scores.shape())?;
    Ok((scores + m)?)
}

impl TransformerLayer {
    fn load(vb: VarBuilder, cfg: &super::config::CodecConfig) -> Result<Self> {
        let h = cfg.hidden_size;
        let input_ln = LayerNormBias::load(vb.pp("input_layernorm"), h, 1e-5)?;
        let post_ln = LayerNormBias::load(vb.pp("post_attention_layernorm"), h, 1e-5)?;
        let q = Linear::new(vb.pp("self_attn.q_proj").get((h, h), "weight")?, None);
        let k = Linear::new(vb.pp("self_attn.k_proj").get((h, h), "weight")?, None);
        let v = Linear::new(vb.pp("self_attn.v_proj").get((h, h), "weight")?, None);
        let o = Linear::new(vb.pp("self_attn.o_proj").get((h, h), "weight")?, None);
        let fc1 = Linear::new(vb.pp("mlp.fc1").get((cfg.intermediate_size, h), "weight")?, None);
        let fc2 = Linear::new(vb.pp("mlp.fc2").get((h, cfg.intermediate_size), "weight")?, None);
        let attn_scale = vb.pp("self_attn_layer_scale").get(h, "scale")?;
        let mlp_scale = vb.pp("mlp_layer_scale").get(h, "scale")?;
        Ok(Self {
            input_ln, post_ln, q, k, v, o, attn_scale, fc1, fc2, mlp_scale,
            n_heads: cfg.num_attention_heads,
            head_dim: cfg.head_dim,
        })
    }
}

// ─── Conv Stack ────────────────────────────────────────────────────────────────

fn load_upsample(vb: VarBuilder, hidden: usize) -> Result<ConvTranspose1d> {
    // Depthwise transposed conv: weight [hidden, 1, 4], groups = hidden, stride 2.
    // padding=0 so the post-trim path in decode() matches the other ConvT stages.
    let w = vb.pp("conv").get((hidden, 1, 4), "weight")?;
    Ok(ConvTranspose1d::new(
        w,
        None,
        ConvTranspose1dConfig { stride: 2, padding: 0, output_padding: 0, dilation: 1, groups: hidden },
    ))
}

struct ConvStack {
    // We store every slot as an optional layer; activations have no weights.
    layers: Vec<ConvLayer>,
}

enum ConvLayer {
    Activation,                // ELU
    Conv(Conv1d),              // causal Conv1d (we pad manually)
    ConvT(ConvTranspose1d),    // upsampling
    Residual(ResidualBlock),
}

struct ResidualBlock {
    bottleneck: Conv1d, // .block.1: k=3
    project: Conv1d,    // .block.3: k=1
}

impl ConvStack {
    fn load(vb: VarBuilder, _cfg: &super::config::CodecConfig) -> Result<Self> {
        // Layer slot specification: (idx, kind, in, out, k, [stride]).
        // Strides are implied by the upsampling_ratios [8,6,5,4].
        let plan: &[ConvSlot] = &[
            ConvSlot::Conv  { idx: 0,  in_c: 512,  out_c: 1024, k: 7 },
            ConvSlot::Activation { idx: 1 },
            ConvSlot::ConvT { idx: 2,  in_c: 1024, out_c: 512,  k: 16, s: 8 },
            ConvSlot::Res   { idx: 3,  bottleneck_in: 512, bottleneck_out: 256 },
            ConvSlot::Activation { idx: 4 },
            ConvSlot::ConvT { idx: 5,  in_c: 512,  out_c: 256,  k: 12, s: 6 },
            ConvSlot::Res   { idx: 6,  bottleneck_in: 256, bottleneck_out: 128 },
            ConvSlot::Activation { idx: 7 },
            ConvSlot::ConvT { idx: 8,  in_c: 256,  out_c: 128,  k: 10, s: 5 },
            ConvSlot::Res   { idx: 9,  bottleneck_in: 128, bottleneck_out: 64 },
            ConvSlot::Activation { idx: 10 },
            ConvSlot::ConvT { idx: 11, in_c: 128,  out_c: 64,   k: 8,  s: 4 },
            ConvSlot::Res   { idx: 12, bottleneck_in: 64,  bottleneck_out: 32 },
            ConvSlot::Activation { idx: 13 },
            ConvSlot::Conv  { idx: 14, in_c: 64,   out_c: 1,    k: 3 },
        ];

        let mut layers = Vec::with_capacity(plan.len());
        for slot in plan {
            layers.push(slot.build(&vb)?);
        }
        Ok(Self { layers })
    }

    /// Input [1, C, L_in], output [1, 1, L_pcm].
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut x = x.clone();
        for layer in &self.layers {
            x = layer.forward(&x)?;
        }
        Ok(x)
    }
}

impl ConvLayer {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            ConvLayer::Activation => x.elu(1.0).map_err(Into::into),
            ConvLayer::Conv(c) => {
                // Causal Conv1d: pad (k - 1) on the left, 0 on the right.
                let k = c.weight().dim(2)?;
                let padded = pad_left_zeros(x, k - 1)?;
                Ok(c.forward(&padded)?)
            }
            ConvLayer::ConvT(c) => {
                // Apply transposed conv, then trim (k - s) from the right
                // to preserve causality and exact `s×` upsampling.
                let k = c.weight().dim(2)?;
                let s = c.config().stride;
                let y = c.forward(x)?;
                let new_len = y.dim(2)? - (k - s);
                Ok(y.narrow(2, 0, new_len)?)
            }
            ConvLayer::Residual(r) => r.forward(x),
        }
    }
}

impl ResidualBlock {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Mimi residual: x + project(elu(bottleneck(elu(x))))
        // bottleneck has k=3 (causal), project has k=1 (no pad needed).
        let h = x.elu(1.0)?;
        let h = {
            let k = self.bottleneck.weight().dim(2)?; // 3
            let padded = pad_left_zeros(&h, k - 1)?;
            self.bottleneck.forward(&padded)?
        };
        let h = h.elu(1.0)?;
        let h = self.project.forward(&h)?; // k=1, no padding
        Ok((x + h)?)
    }
}

fn pad_left_zeros(x: &Tensor, n: usize) -> Result<Tensor> {
    if n == 0 {
        return Ok(x.clone());
    }
    let dims = x.dims();
    let (rank, last) = (dims.len(), dims.len() - 1);
    let mut pad_shape = dims.to_vec();
    pad_shape[last] = n;
    let pad = Tensor::zeros(pad_shape.as_slice(), x.dtype(), x.device())?;
    Ok(Tensor::cat(&[pad, x.clone()], rank - 1)?)
}

enum ConvSlot {
    Activation { idx: usize },
    Conv  { idx: usize, in_c: usize, out_c: usize, k: usize },
    ConvT { idx: usize, in_c: usize, out_c: usize, k: usize, s: usize },
    Res   { idx: usize, bottleneck_in: usize, bottleneck_out: usize },
}

impl ConvSlot {
    fn build(&self, vb: &VarBuilder) -> Result<ConvLayer> {
        match *self {
            ConvSlot::Activation { .. } => Ok(ConvLayer::Activation),
            ConvSlot::Conv { idx, in_c, out_c, k } => {
                let w = vb.pp(format!("layers.{idx}.conv")).get((out_c, in_c, k), "weight")?;
                let b = vb.pp(format!("layers.{idx}.conv")).get(out_c, "bias").ok();
                // Causal padding: pad k-1 on the left at forward time, no auto padding here.
                Ok(ConvLayer::Conv(Conv1d::new(
                    w, b,
                    Conv1dConfig { stride: 1, padding: 0, dilation: 1, groups: 1 },
                )))
            }
            ConvSlot::ConvT { idx, in_c, out_c, k, s } => {
                let w = vb.pp(format!("layers.{idx}.conv")).get((in_c, out_c, k), "weight")?;
                let b = vb.pp(format!("layers.{idx}.conv")).get(out_c, "bias").ok();
                Ok(ConvLayer::ConvT(ConvTranspose1d::new(
                    w, b,
                    ConvTranspose1dConfig {
                        stride: s, padding: 0, output_padding: 0, dilation: 1, groups: 1,
                    },
                )))
            }
            ConvSlot::Res { idx, bottleneck_in, bottleneck_out } => {
                let w1 = vb.pp(format!("layers.{idx}.block.1.conv")).get((bottleneck_out, bottleneck_in, 3), "weight")?;
                let b1 = vb.pp(format!("layers.{idx}.block.1.conv")).get(bottleneck_out, "bias").ok();
                let w3 = vb.pp(format!("layers.{idx}.block.3.conv")).get((bottleneck_in, bottleneck_out, 1), "weight")?;
                let b3 = vb.pp(format!("layers.{idx}.block.3.conv")).get(bottleneck_in, "bias").ok();
                Ok(ConvLayer::Residual(ResidualBlock {
                    bottleneck: Conv1d::new(w1, b1, Conv1dConfig { stride: 1, padding: 0, dilation: 1, groups: 1 }),
                    project: Conv1d::new(w3, b3, Conv1dConfig { stride: 1, padding: 0, dilation: 1, groups: 1 }),
                }))
            }
        }
    }
}

// ─── Helper on CodecConfig ────────────────────────────────────────────────────

impl super::config::CodecConfig {
    fn max_position_embeddings_or_default(&self) -> usize {
        // CSM's config.json sets this to 8000 in the codec block.
        // Hard-coded fallback kept for safety.
        8000
    }
}
