"""
Parity oracle for the Rust port. Runs the same prompt through HF transformers
on CPU with deterministic argmax sampling and dumps the same fields the Rust
`--smoke` flag prints. Compare side by side.

Rust output to compare against (from `./target/debug/csm-tts --cpu --smoke`):
    tokenize: 7 tokens ([128000, 58, 15, 60, 15339]…)
    backbone: hidden dim=[2048], logits dim=[2051], argmax id=1698 (logit=17.583)
    depth:   first 5 codes = [1698, 1189, 505, 281, 1254]
"""
import os
import sys

import torch
from transformers import AutoProcessor, CsmForConditionalGeneration

MODEL_DIR = os.environ.get(
    "CSM_MODEL_DIR",
    os.path.join(os.path.dirname(__file__), "..", "models", "sesame_csm_merged"),
)
PROMPT = "hello world"
SPEAKER = 0

torch.set_grad_enabled(False)
torch.manual_seed(0)

print(f"loading {MODEL_DIR}")
processor = AutoProcessor.from_pretrained(MODEL_DIR)
model = CsmForConditionalGeneration.from_pretrained(MODEL_DIR, torch_dtype=torch.float32).to("cpu")
model.eval()

# ── 1. Tokenize same as Rust: `[{speaker}]{text}` with add_special_tokens=True.
inputs = processor(f"[{SPEAKER}]{PROMPT}", add_special_tokens=True)
input_ids = inputs["input_ids"]
if isinstance(input_ids, list):
    input_ids = torch.tensor([input_ids], dtype=torch.long)
elif input_ids.dim() == 1:
    input_ids = input_ids.unsqueeze(0)

ids_flat = input_ids[0].tolist()
print(f"tokenize: {len(ids_flat)} tokens ({ids_flat[:5]}…) full={ids_flat}")

# ── 2. Backbone forward → final hidden state + codebook 0 logits.
# Embed text tokens via the model's text embedding then run the backbone.
text_embeds = model.embed_text_tokens(input_ids)  # [1, T, H]
backbone_out = model.backbone_model(inputs_embeds=text_embeds, use_cache=False)
hidden = backbone_out.last_hidden_state[0, -1]  # [H]
logits = model.lm_head(hidden)                  # [V_codebook]
argmax = int(logits.argmax().item())
top5 = torch.topk(logits, 5)
print(
    f"backbone: hidden dim={list(hidden.shape)}, logits dim={list(logits.shape)}, "
    f"argmax id={argmax} (logit={logits[argmax].item():.3f})"
)
print(
    f"backbone: hidden mean={hidden.mean().item():+.4f} std={hidden.std().item():.4f} "
    f"abs_max={hidden.abs().max().item():.4f}"
)
print(
    f"backbone: top5 logits = "
    + ", ".join(f"({int(i)}:{v.item():.3f})" for v, i in zip(top5.values, top5.indices))
)

# ── 3. Depth decoder greedy: feed backbone hidden + code 0, get codes 1..31.
code_0 = argmax
codes = [code_0]

# Build depth input embeds: position 0 = projector(backbone_hidden),
# positions 1..31 = projector(codebook_embed[(c-1)*V + codes[c-1]]).
# HF's depth decoder takes either input_ids (with codebook offsets) or inputs_embeds.
# Using inputs_embeds keeps us aligned with how the Rust port does it.

V = model.config.vocab_size  # 2051
H_bb = model.config.hidden_size  # 2048

embed_codes = model.depth_decoder.model.embed_tokens.weight  # [32*V, H_bb]
heads = model.depth_decoder.codebooks_head.weight  # [31, H_d, V] Parameter

# HF's depth decoder applies inputs_embeds_projector internally; feed it in
# backbone hidden dim (2048), not depth hidden dim (1024).
past_kv = None
# Position 0: raw backbone hidden.
emb = hidden.unsqueeze(0).unsqueeze(0)  # [1, 1, H_bb]
out = model.depth_decoder.model(inputs_embeds=emb, use_cache=True, past_key_values=past_kv)
past_kv = out.past_key_values

for c in range(1, model.config.num_codebooks):
    prev = codes[c - 1]
    offset = (c - 1) * V
    row = embed_codes[offset + prev].unsqueeze(0).unsqueeze(0)  # [1, 1, H_bb]
    out = model.depth_decoder.model(inputs_embeds=row, use_cache=True, past_key_values=past_kv)
    past_kv = out.past_key_values
    last_h = out.last_hidden_state[0, -1]  # [H_d]
    head_w = heads[c - 1]  # [H_d, V]
    logits_c = last_h @ head_w
    code_c = int(logits_c.argmax().item())
    codes.append(code_c)

print(f"depth:   generated {len(codes)} codes (first 5 = {codes[:5]})")
print(f"depth:   all codes = {codes}")

# ── 4. Mimi decode: feed the same 4-frame buffer the Rust smoke uses.
codes_tensor = torch.tensor([codes], dtype=torch.long)              # [1, 32]
codes_t = codes_tensor.unsqueeze(-1).expand(1, 32, 4).contiguous()  # [B=1, n_q=32, T=4]
audio = model.codec_model.decode(codes_t).audio_values              # [1, 1, T_pcm]
pcm = audio[0, 0].float().cpu()
rms = float(pcm.pow(2).mean().sqrt())
peak = float(pcm.abs().max())
print(
    f"mimi.decode: ok {pcm.numel()} samples ({pcm.numel()/24000:.3f}s @ 24000 Hz), "
    f"rms={rms:.4f}, peak={peak:.4f}"
)
print(f"mimi.decode: first 10 samples = {[f'{v:+.4f}' for v in pcm[:10].tolist()]}")
print(f"mimi.decode: samples [3840:3850] = {[f'{v:+.4f}' for v in pcm[3840:3850].tolist()]}")
