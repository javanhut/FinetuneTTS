//! CSM inference engine.
//!
//! Generation loop, per frame:
//!   1. Backbone step → (hidden_t, codebook_0 logits) → sample code_0
//!   2. Depth decoder generates codebooks 1..31 conditioned on hidden_t and code_0
//!   3. Stop if code_0 hits the audio_eos sentinel; else embed all 32 codes
//!      summed as the next backbone input.
//! Then Mimi decodes the [T, 32] code matrix → mono f32 PCM @ 24kHz.

mod backbone;
mod config;
mod depth;
mod mimi;
mod sampling;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;

pub use config::CsmConfig;

use crate::tokenizer::TextTokenizer;
use backbone::Backbone;
use depth::DepthDecoder;
use mimi::MimiCodec;
use sampling::{SamplingParams, sample};

pub struct Engine {
    config: CsmConfig,
    device: Device,
    tokenizer: TextTokenizer,
    backbone: Backbone,
    depth: DepthDecoder,
    mimi: MimiCodec,
    /// Single GPU stream; serialize access like `_gpu_lock` in the Python worker.
    gpu_lock: Mutex<()>,
}

pub struct GenerateOptions {
    pub speaker: u32,
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            speaker: 0,
            max_new_tokens: 1250, // ~100s ceiling, matches Python worker
            temperature: 0.9,
            top_k: 50,
        }
    }
}

impl Engine {
    pub fn load(model_dir: &Path, force_cpu: bool) -> Result<Self> {
        let device = pick_device(force_cpu)?;
        tracing::info!(?device, "selected device");

        let config = CsmConfig::load(model_dir)
            .with_context(|| format!("load config from {}", model_dir.display()))?;
        let tokenizer = TextTokenizer::load(model_dir)?;
        let shards = list_safetensor_shards(model_dir)?;

        // Single mmap'd VarBuilder shared across components. The `unsafe` is
        // standard for safetensors mmap — the file must not be mutated while
        // mapped, which is trivially true for our read-only model dir.
        // CPU lacks first-class F16 kernel coverage in candle (RmsNorm, attn);
        // up-cast to F32 there. Keep F16 on GPU where it's the native fast path.
        let load_dtype = if device.is_cpu() { DType::F32 } else { DType::F16 };
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&shards, load_dtype, &device)?
        };

        let backbone = Backbone::load(vb.clone(), &config, &device).context("load backbone")?;
        let depth = DepthDecoder::load(vb.clone(), &config, &device).context("load depth decoder")?;
        let mimi = MimiCodec::load(vb.clone(), &config, &device).context("load mimi codec")?;

        Ok(Self {
            config,
            device,
            tokenizer,
            backbone,
            depth,
            mimi,
            gpu_lock: Mutex::new(()),
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.config.codec.sampling_rate
    }

    /// Exercise the model end-to-end except for Mimi's transformer + conv
    /// decoder. Returns a one-line diagnostic per stage. Used by `--smoke`.
    pub fn smoke_forward(&self) -> Result<Vec<String>> {
        use candle_core::DType;
        let mut log = Vec::new();
        let _guard = self.gpu_lock.lock().unwrap();

        // 1. Tokenize a small fixed prompt.
        let ids = self.tokenizer.encode("hello world", 0)?;
        log.push(format!("tokenize: {} tokens ({:?}…)", ids.len(), &ids[..ids.len().min(5)]));

        // 2. Prefill backbone with the prompt; keep final hidden + codebook-0 logits.
        let mut cache = self.backbone.new_kv_cache();
        let mut last_hidden = None;
        let mut last_logits = None;
        for &id in &ids {
            let embed = self.backbone.embed_text(id)?.unsqueeze(0)?;
            let (h, l) = self.backbone.step(&embed, &mut cache)?;
            last_hidden = Some(h);
            last_logits = Some(l);
        }
        let hidden = last_hidden.unwrap();
        let logits = last_logits.unwrap();
        let logits_f32 = logits.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let argmax = logits_f32
            .iter().enumerate()
            .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) });
        log.push(format!(
            "backbone: hidden dim={:?}, logits dim={:?}, argmax id={} (logit={:.3})",
            hidden.dims(), logits.dims(), argmax.0, argmax.1
        ));

        // 3. Depth decoder: generate one frame using a fixed code_0 (a non-EOS sentinel).
        let params = SamplingParams { temperature: 1.0, top_k: 1 }; // deterministic argmax
        let code_0 = if argmax.0 == self.config.codebook_eos_token_id as usize { 1 } else { argmax.0 as u32 };
        let frame = self.depth.generate_frame(&self.backbone, &hidden, code_0, &params)?;
        log.push(format!("depth: generated {} codes (first 5 = {:?})", frame.len(), &frame[..frame.len().min(5)]));
        log.push(format!("depth: all codes = {:?}", frame));

        // 4. Mimi quantizer dequant: feed a few fake frames, check hidden shape.
        let fake_codes: Vec<Vec<u32>> = (0..4).map(|_| frame.clone()).collect();
        match self.mimi.quantizer_decode(&fake_codes, &self.device) {
            Ok(t) => log.push(format!("mimi.dequant: ok shape={:?}", t.dims())),
            Err(e) => log.push(format!("mimi.dequant: FAILED — {e}")),
        }

        // 5. Mimi full decode end-to-end: codes → PCM.
        match self.mimi.decode(&fake_codes, &self.device) {
            Ok(pcm) => {
                let rms = (pcm.iter().map(|x| x * x).sum::<f32>() / pcm.len().max(1) as f32).sqrt();
                let peak = pcm.iter().cloned().fold(0.0_f32, |a, b| a.max(b.abs()));
                log.push(format!(
                    "mimi.decode: ok {} samples ({:.3}s @ {} Hz), rms={:.4}, peak={:.4}",
                    pcm.len(),
                    pcm.len() as f32 / self.config.codec.sampling_rate as f32,
                    self.config.codec.sampling_rate,
                    rms, peak
                ));
                log.push(format!(
                    "mimi.decode: first 10 samples = {:?}",
                    pcm.iter().take(10).map(|v| format!("{:+.4}", v)).collect::<Vec<_>>()
                ));
                log.push(format!(
                    "mimi.decode: samples [3840:3850] = {:?}",
                    pcm.iter().skip(3840).take(10).map(|v| format!("{:+.4}", v)).collect::<Vec<_>>()
                ));
            }
            Err(e) => log.push(format!("mimi.decode: FAILED — {e}")),
        }

        Ok(log)
    }

    /// Blocking; call from a `spawn_blocking` task.
    pub fn generate(&self, text: &str, opts: GenerateOptions) -> Result<Vec<f32>> {
        let prompt_ids = self.tokenizer.encode(text, opts.speaker)?;
        let _guard = self.gpu_lock.lock().unwrap();
        tracing::debug!(prompt_len = prompt_ids.len(), "prefill start");

        let codes = self.generate_codes(&prompt_ids, &opts)?;
        tracing::debug!(frames = codes.len(), "generated codes");

        let pcm = self.mimi.decode(&codes, &self.device)?;
        Ok(pcm)
    }

    fn generate_codes(
        &self,
        prompt_ids: &[u32],
        opts: &GenerateOptions,
    ) -> Result<Vec<Vec<u32>>> {
        let params = SamplingParams {
            temperature: opts.temperature,
            top_k: opts.top_k,
        };
        let mut cache = self.backbone.new_kv_cache();

        // Prefill: embed and step through each text token. We discard the
        // intermediate codebook-0 logits and keep only the final hidden state.
        if prompt_ids.is_empty() {
            anyhow::bail!("empty prompt");
        }
        let mut last_hidden = None;
        let mut last_logits = None;
        for &id in prompt_ids {
            let embed = self.backbone.embed_text(id)?.unsqueeze(0)?; // [1, H]
            let (h, l) = self.backbone.step(&embed, &mut cache)?;
            last_hidden = Some(h);
            last_logits = Some(l);
        }
        let mut backbone_hidden = last_hidden.unwrap();
        let mut codebook0_logits = last_logits.unwrap();

        // Autoregressive frame loop.
        let mut frames: Vec<Vec<u32>> = Vec::with_capacity(opts.max_new_tokens / 2);
        for _ in 0..opts.max_new_tokens {
            // Sample codebook 0 from backbone logits.
            let code_0 = sample(&codebook0_logits, &params)?;

            // Terminal token? Two sentinels are possible here — be conservative
            // and check both. `audio_eos_token_id` is defined in the text-side
            // vocab but the lm_head outputs over the codebook vocab, so the
            // practical EOS is `codebook_eos_token_id` (= 0).
            if code_0 == self.config.codebook_eos_token_id {
                break;
            }

            // Depth decoder fills in codebooks 1..31.
            let codes = self
                .depth
                .generate_frame(&self.backbone, &backbone_hidden, code_0, &params)?;
            debug_assert_eq!(codes.len(), self.config.num_codebooks);
            frames.push(codes.clone());

            // Embed this frame back into the backbone for step t+1.
            let next_embed = self.backbone.embed_audio_frame(&codes)?.unsqueeze(0)?;
            let (h, l) = self.backbone.step(&next_embed, &mut cache)?;
            backbone_hidden = h;
            codebook0_logits = l;
        }

        if frames.is_empty() {
            anyhow::bail!("no audio frames generated (EOS before first frame)");
        }
        Ok(frames)
    }
}

fn pick_device(force_cpu: bool) -> Result<Device> {
    if force_cpu {
        return Ok(Device::Cpu);
    }
    #[cfg(feature = "cuda")]
    {
        if let Ok(d) = Device::new_cuda(0) {
            return Ok(d);
        }
    }
    #[cfg(feature = "metal")]
    {
        if let Ok(d) = Device::new_metal(0) {
            return Ok(d);
        }
    }
    Ok(Device::Cpu)
}

fn list_safetensor_shards(model_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut shards: Vec<PathBuf> = std::fs::read_dir(model_dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    shards.sort();
    if shards.is_empty() {
        anyhow::bail!("no .safetensors shards in {}", model_dir.display());
    }
    Ok(shards)
}
