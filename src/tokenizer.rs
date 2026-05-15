//! Thin wrapper over HF `tokenizers` crate. Pure Rust — no Python.

use std::path::Path;

use anyhow::{Context, Result};
use tokenizers::Tokenizer;

pub struct TextTokenizer {
    inner: Tokenizer,
}

impl TextTokenizer {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("tokenizer.json");
        let inner = Tokenizer::from_file(&path)
            .map_err(|e| anyhow::anyhow!("load tokenizer at {}: {e}", path.display()))?;
        Ok(Self { inner })
    }

    /// CSM expects `[<speaker>]<text>`; the speaker tag is part of the text
    /// stream, not a separate input. Add BOS/special tokens like the
    /// transformers processor does (add_special_tokens=True).
    pub fn encode(&self, text: &str, speaker: u32) -> Result<Vec<u32>> {
        let prompt = format!("[{speaker}]{text}");
        let encoded = self
            .inner
            .encode(prompt, true)
            .map_err(|e| anyhow::anyhow!("tokenize: {e}"))
            .context("encode prompt")?;
        Ok(encoded.get_ids().to_vec())
    }
}
