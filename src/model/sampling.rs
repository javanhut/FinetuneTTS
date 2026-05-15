//! Top-k temperature sampling on a 1-D logits tensor.
//! Mirrors the Python worker's settings (temperature=0.9, top_k=50).
//!
//! Pulled to CPU before sampling because the random draw is trivial and
//! avoids needing a CUDA RNG dependency.

use anyhow::{Context, Result};
use candle_core::{DType, Tensor};
use rand::Rng;

#[derive(Clone, Copy, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self { temperature: 0.9, top_k: 50 }
    }
}

pub fn sample(logits: &Tensor, params: &SamplingParams) -> Result<u32> {
    let logits = logits.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    sample_vec(&logits, params)
}

pub fn sample_vec(logits: &[f32], params: &SamplingParams) -> Result<u32> {
    debug_assert!(!logits.is_empty(), "empty logits");
    let temp = params.temperature.max(1e-5);
    let k = params.top_k.max(1).min(logits.len());

    // Top-k via partial sort on (index, logit/temp).
    let mut indexed: Vec<(usize, f32)> =
        logits.iter().enumerate().map(|(i, &x)| (i, x / temp)).collect();
    indexed.select_nth_unstable_by(k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap());
    indexed.truncate(k);

    // Softmax over the survivors (max-subtract for numerical stability).
    let max = indexed.iter().map(|(_, x)| *x).fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = indexed
        .into_iter()
        .map(|(i, x)| (i, (x - max).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    if sum <= 0.0 || !sum.is_finite() {
        anyhow::bail!("degenerate softmax (sum={sum})");
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }

    // Multinomial draw via cumulative sum.
    let r: f32 = rand::thread_rng().gen_range(0.0..1.0);
    let mut acc = 0.0;
    for (idx, p) in &probs {
        acc += *p;
        if r <= acc {
            return Ok(*idx as u32);
        }
    }
    // Floating-point slack: return the last index.
    Ok(probs.last().context("top-k empty")?.0 as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_when_temp_low() {
        let logits = vec![0.1, 0.2, 5.0, 0.05];
        let params = SamplingParams { temperature: 0.01, top_k: 4 };
        // With near-zero temperature, sampling collapses onto index 2.
        for _ in 0..20 {
            assert_eq!(sample_vec(&logits, &params).unwrap(), 2);
        }
    }

    #[test]
    fn respects_top_k_one() {
        let logits = vec![1.0, 2.0, 3.0, 4.0];
        let params = SamplingParams { temperature: 1.0, top_k: 1 };
        for _ in 0..20 {
            assert_eq!(sample_vec(&logits, &params).unwrap(), 3);
        }
    }
}
