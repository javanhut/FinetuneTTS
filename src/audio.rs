//! Post-processing + WAV encoding. Ported from tts_worker.py.

use std::io::Cursor;

use anyhow::Result;

const SILENCE_RMS: f32 = 1e-3;

/// Walk back from the end in 200ms windows; stop at the first non-silent one.
/// Leave 100ms of padding so the cut isn't audible. Mirrors the Python impl.
pub fn trim_trailing_silence(wav: &[f32], sample_rate: u32) -> &[f32] {
    if wav.is_empty() {
        return wav;
    }
    let win = (sample_rate as usize) / 5; // 200 ms
    let mut end = wav.len();
    while end > win {
        let seg = &wav[end - win..end];
        let sum_sq: f32 = seg.iter().map(|x| x * x).sum();
        let rms = (sum_sq / seg.len() as f32).sqrt();
        if rms > SILENCE_RMS {
            break;
        }
        end -= win;
    }
    let pad = win / 2;
    &wav[..(end + pad).min(wav.len())]
}

/// Encode mono float PCM to a 16-bit PCM WAV byte buffer.
pub fn encode_wav(pcm: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let trimmed = trim_trailing_silence(pcm, sample_rate);
    let mut buf = Cursor::new(Vec::with_capacity(trimmed.len() * 2 + 44));
    {
        let mut w = hound::WavWriter::new(&mut buf, spec)?;
        for &s in trimmed {
            let clamped = s.clamp(-1.0, 1.0);
            w.write_sample((clamped * i16::MAX as f32) as i16)?;
        }
        w.finalize()?;
    }
    Ok(buf.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trims_trailing_zeros() {
        let mut wav = vec![0.5_f32; 24_000]; // 1s of signal
        wav.extend(std::iter::repeat(0.0).take(24_000)); // 1s of silence
        let trimmed = trim_trailing_silence(&wav, 24_000);
        assert!(trimmed.len() < wav.len());
        assert!(trimmed.len() >= 24_000);
    }

    #[test]
    fn empty_is_empty() {
        assert!(trim_trailing_silence(&[], 24_000).is_empty());
    }
}
