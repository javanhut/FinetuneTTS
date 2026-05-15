//! Depth decoder: predicts codebooks 1..31 conditioned on the backbone's
//! hidden state and the previously sampled codes for the same frame.
//! Codebook 0 is predicted by the backbone's `lm_head`.
//!
//! Verified against checkpoint shapes:
//!   depth_decoder.model.inputs_embeds_projector.weight   [1024, 2048]
//!   depth_decoder.model.layers.{0..3}.self_attn.q_proj   [1024, 1024]   ( 8 × 128)
//!   depth_decoder.model.layers.{0..3}.self_attn.k_proj   [ 256, 1024]   ( 2 × 128)  GQA
//!   depth_decoder.model.layers.{0..3}.mlp.gate_proj      [8192, 1024]
//!   depth_decoder.model.norm.weight                      [1024]
//!   depth_decoder.codebooks_head.weight                  [31, 1024, 2051]
//!
//! Per-frame loop (positions 0..31, predictions at 1..31 → codes 1..31):
//!   1. x_0 = projector(backbone_hidden)                            // pos 0
//!   2. d_0 = depth(x_0)                                           // (head[0] would predict at pos 1)
//!   3. for c in 1..32:
//!        x_c = projector(embed_codes[(c-1) * vocab + code[c-1]])  // pos c
//!        d_c = depth(x_c)
//!        logits = codebooks_head[c-1] @ d_c                       // predicts code[c]
//!        code[c] = sample(logits)
//!
//! Codebook 0 enters from `Engine::generate_codes` (sampled from backbone's lm_head).

use std::sync::Arc;

use anyhow::Result;
use candle_core::{DType, Device, IndexOp, Module, Tensor};
use candle_nn::{Linear, RmsNorm, VarBuilder};

use super::backbone::{Backbone, BackboneShape, DecoderLayer, RopeCache};
use super::config::CsmConfig;
use super::sampling::{SamplingParams, sample};

pub struct DepthDecoder {
    projector: Linear,           // [depth_hidden, backbone_hidden]
    layers: Vec<DecoderLayer>,
    norm: RmsNorm,
    /// Per-codebook output heads. Stored as [31, depth_hidden, vocab].
    /// We slice along dim 0 at inference time.
    codebooks_head: Tensor,
    shape: BackboneShape,
    pub device: Device,
    pub num_codebooks: usize,
    pub vocab: usize,
}

impl DepthDecoder {
    pub fn load(vb: VarBuilder, cfg: &CsmConfig, device: &Device) -> Result<Self> {
        let dcfg = &cfg.depth;
        let shape = BackboneShape {
            hidden_size: dcfg.hidden_size,
            intermediate_size: dcfg.intermediate_size,
            num_heads: dcfg.num_attention_heads,
            num_kv_heads: dcfg.num_key_value_heads,
            head_dim: dcfg.head_dim,
            num_codebooks: cfg.num_codebooks,
            codebook_vocab: dcfg.vocab_size,
            audio_eos_token_id: cfg.audio_eos_token_id,
            rms_eps: dcfg.rms_norm_eps,
        };

        let model = vb.pp("depth_decoder.model");
        let projector = Linear::new(
            model
                .pp("inputs_embeds_projector")
                .get((dcfg.hidden_size, dcfg.backbone_hidden_size), "weight")?,
            None,
        );

        let rope = Arc::new(RopeCache::llama3(
            dcfg.head_dim,
            dcfg.max_position_embeddings,
            dcfg.rope_theta,
            &dcfg.rope_scaling,
            device,
        )?);

        let mut layers = Vec::with_capacity(dcfg.num_hidden_layers);
        for i in 0..dcfg.num_hidden_layers {
            layers.push(DecoderLayer::load(model.pp(format!("layers.{i}")), &shape, rope.clone())?);
        }
        let norm = RmsNorm::new(model.pp("norm").get(dcfg.hidden_size, "weight")?, dcfg.rms_norm_eps);

        // codebooks_head shape: [num_codebooks-1, depth_hidden, vocab]
        let codebooks_head = vb.pp("depth_decoder.codebooks_head").get(
            (cfg.num_codebooks - 1, dcfg.hidden_size, dcfg.vocab_size),
            "weight",
        )?;

        Ok(Self {
            projector,
            layers,
            norm,
            codebooks_head,
            shape,
            device: device.clone(),
            num_codebooks: cfg.num_codebooks,
            vocab: dcfg.vocab_size,
        })
    }

    /// Generate codebooks 1..num_codebooks-1 for one frame. `code_0` is the
    /// codebook-0 token already sampled from the backbone. `backbone_hidden`
    /// is the [hidden_size] vector from the backbone at this frame.
    pub fn generate_frame(
        &self,
        backbone: &Backbone,
        backbone_hidden: &Tensor,
        code_0: u32,
        params: &SamplingParams,
    ) -> Result<Vec<u32>> {
        let mut codes = Vec::with_capacity(self.num_codebooks);
        codes.push(code_0);

        // Fresh KV cache per frame.
        let mut kv: Vec<Option<(Tensor, Tensor)>> = (0..self.layers.len()).map(|_| None).collect();

        // Position 0: projected backbone hidden state.
        let h = backbone_hidden.to_dtype(DType::F32)?.unsqueeze(0)?; // [1, H_bb]
        let mut x = self.projector.forward(&h)?; // [1, H_depth]
        x = x.unsqueeze(0)?; // [1, 1, H_depth]

        // Step 0: emits nothing (predictions start at position 1).
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x, 0, &mut kv[i])?;
        }
        let mut pos = 1usize;

        for c in 1..self.num_codebooks {
            // Embed the previously-sampled code with codebook offset (c - 1).
            let prev = codes[c - 1];
            let cb_offset = (c - 1) as u32 * self.shape.codebook_vocab as u32;
            let id = Tensor::new(&[cb_offset + prev], &self.device)?;
            // Reuse backbone's embed_codes table (tied).
            let row = backbone.embed_codes_row(&id)?; // [1, H_bb]
            let xin = self.projector.forward(&row.to_dtype(DType::F32)?)?
                .unsqueeze(0)?; // [1, 1, H_depth]

            let mut x = xin;
            for (i, layer) in self.layers.iter().enumerate() {
                x = layer.forward(&x, pos, &mut kv[i])?;
            }
            let x = self.norm.forward(&x)?;
            let last = x.i((0, 0))?; // [H_depth]

            // Head (c-1) → logits [vocab].
            let head = self.codebooks_head.i(c - 1)?; // [H_depth, vocab]
            let logits = last.unsqueeze(0)?.matmul(&head)?.squeeze(0)?;
            let code = sample(&logits, params)?;
            codes.push(code);
            pos += 1;
        }

        Ok(codes)
    }
}
