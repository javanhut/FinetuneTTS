# csm-tts

Single-binary, pure-Rust inference server for Sesame CSM (text-to-speech). No
Python at runtime, no PyTorch, no HF transformers — just a `cargo build` away
from a deployable artifact that ingests text and returns 24 kHz mono WAV.

The model math has been verified **bit-exact** against the official HF
transformers PyTorch implementation. See [Testing](#testing).


## Architecture

```
text  ──► tokenizer (HF tokenizers crate, pure Rust)
          │
          ▼
   ┌─ backbone ────────────────────────────────────────────────┐
   │   16-layer Llama3 decoder                                  │
   │   RmsNorm · scaled RoPE · GQA (32q/8kv) · SwiGLU · KV cache│
   │   embed_text  →  hidden [2048]  →  lm_head → codebook-0    │
   └─────────────────────────────────────────────────────────────┘
          │ hidden_t, code_0
          ▼
   ┌─ depth decoder ───────────────────────────────────────────┐
   │   4 layers, inputs_embeds_projector, 31 codebook heads     │
   │   autoregressive sweep over codebooks 1..31                │
   └─────────────────────────────────────────────────────────────┘
          │ [T, 32] RVQ codes
          ▼
   ┌─ mimi codec (decode-only) ────────────────────────────────┐
   │   quantizer (1 semantic + 31 acoustic RVQ, EMA codebook)   │
   │   ↓                                                         │
   │   upsample 2× (compress=2 → 25 Hz)                         │
   │   ↓                                                         │
   │   8-layer transformer (LayerNorm-bias, GELU, layer-scale,  │
   │   sliding-window 250 causal attention)                     │
   │   ↓                                                         │
   │   conv decoder: 15-slot causal stack, upsample 8×6×5×4     │
   └─────────────────────────────────────────────────────────────┘
          │
          ▼
       PCM @ 24 kHz  ──►  hound WAV encode  ──►  audio/wav
```

Built on:
- [`candle`](https://github.com/huggingface/candle) for tensor ops, CUDA via `cudarc`, mmap'd safetensors.
- [`tokenizers`](https://github.com/huggingface/tokenizers) for the Llama-3 tokenizer (pure Rust).
- [`axum`](https://github.com/tokio-rs/axum) for the HTTP layer.


## Build

Rust 2024 edition, requires rustc ≥ 1.85.

```sh
# CPU (any platform)
cargo build --release --no-default-features --features cpu

# NVIDIA GPU (Linux/Windows with CUDA toolkit installed)
cargo build --release --features cuda

# Apple Silicon (Metal)
cargo build --release --no-default-features --features metal
```

The release profile uses fat LTO, single codegen unit, stripped symbols,
`panic=abort` — expect a small (single-file) binary with no extra runtime deps.

The model checkpoint is expected at `models/sesame_csm_merged/` (override with
`CSM_MODEL_DIR`). All 537 tensors are mmap'd at startup; cold start is ~1.6s
on CPU for shape validation + tokenizer load.


## Run

```sh
# Start the server (defaults: 0.0.0.0:8080, CUDA → Metal → CPU)
./target/release/csm-tts

# Force CPU
./target/release/csm-tts --cpu

# Custom bind, alternate model dir
CSM_BIND=127.0.0.1:9000 CSM_MODEL_DIR=/path/to/model ./target/release/csm-tts
```

### API

`POST /v1/tts` → `audio/wav`

```json
{ "text": "hello world", "speaker": 0 }
```

`GET /healthz` → `ok`

Example:

```sh
curl -X POST http://localhost:8080/v1/tts \
    -H 'Content-Type: application/json' \
    -d '{"text":"hello world","speaker":0}' \
    -o out.wav
aplay out.wav
```


## Testing

Four layers, all wired up via the [Makefile](./Makefile):

| Layer | `make` target | Validates |
|---|---|---|
| Unit | `make test` | silence trim, top-k sampling, primitives |
| Smoke (load + forward) | `make smoke` | weight shapes, dtype, mmap, backbone + depth + Mimi forward pass |
| Python parity | `make parity` | bit-exact match to HF transformers reference |
| End-to-end | `make audio` | full `/v1/tts` request → WAV file |

### Parity result

For the prompt `[0]hello world` with greedy decoding, Rust and Python produce
**identical** outputs:

```
Backbone:  argmax id=1698 (logit=17.583)            ← matches
Depth:     [1698, 1189, 505, 281, 1254, 1801, …]    ← all 32 codes match
Mimi:      7680 samples, rms=0.1083, peak=0.7378    ← matches to f32 precision
```

The Python oracle script lives at `scripts/parity_dump.py` — keep it around
as a permanent regression check.


## Project layout

```
src/
  main.rs            entrypoint + CLI
  server.rs          axum HTTP layer (/v1/tts, /healthz)
  audio.rs           WAV encode, silence trim
  tokenizer.rs       HF tokenizers wrapper
  model/
    mod.rs           Engine: load + generate
    config.rs        typed view over config.json
    backbone.rs      16-layer Llama3 decoder
    depth.rs         4-layer codebook predictor
    mimi.rs          quantizer + transformer + conv decoder
    sampling.rs      top-k temperature sampling

scripts/
  parity_dump.py     Python oracle for bit-exact diffs

models/sesame_csm_merged/   safetensors checkpoint + tokenizer (not in repo)

main.go              legacy: Go gateway (kept for reference)
tts_worker.py        legacy: Python inference worker (kept as oracle)
```


## Status

| | |
|---|---|
| Backbone numerics | Bit-exact vs HF transformers |
| Depth decoder numerics | Bit-exact vs HF transformers |
| Mimi codec numerics | Match to 1 ULP of f32 |
| End-to-end audio | Verified — produces intelligible speech |
| CPU build | Tested |
| CUDA build | Compiles, untested in dev env (no GPU) |
| Metal build | Compiles, untested |

### Performance

- **CPU dev build**: ~36s per 1s audio (debug + unoptimized matmul). Useful for testing only.
- **CPU release build**: expect ~5–10× faster.
- **CUDA release build**: expected realtime or faster; not benchmarked.
- **Cold start**: ~1.6s (mmap + tokenizer + dtype prep). No torch import to wait on.


## Known limitations

- Sampling RNG is not seedable from the API. Add a `--seed` flag if you need
  reproducible audio for golden-file tests.
- EOS detection uses `codebook_eos_token_id` (=0). HF's behavior here was
  inferred from the config, not from running the reference end-to-end — if you
  see truncated audio, this is the first place to look.
- Mimi's sliding-window attention is implemented but not exercised in normal
  use (typical TTS sequences are well under 250 frames). Verify if you push
  past 20 seconds of generation.
