# tts_worker.py — Python inference sidecar. One process, model pinned in VRAM.
import io, os, threading, torch, numpy as np, soundfile as sf
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel
from transformers import CsmForConditionalGeneration, AutoProcessor

SAMPLE_RATE = 24000
# CSM emits ~12.5 audio frames/sec; ~80 ms per frame. Trim runs of silence
# longer than ~200 ms at the tail so a missed EOS doesn't pad to max_new_tokens.
SILENCE_RMS = 1e-3
SILENCE_TAIL_SAMPLES = SAMPLE_RATE // 5  # 200 ms


def trim_trailing_silence(wav: np.ndarray) -> np.ndarray:
    if wav.size == 0:
        return wav
    win = SILENCE_TAIL_SAMPLES
    # walk back from the end in 200 ms windows; stop at first non-silent one
    end = wav.size
    while end > win:
        seg = wav[end - win : end]
        if np.sqrt(np.mean(seg.astype(np.float32) ** 2)) > SILENCE_RMS:
            break
        end -= win
    # leave 100 ms of padding so the cut isn't audible
    return wav[: min(wav.size, end + win // 2)]

MODEL_DIR = os.environ.get(
    "CSM_MODEL_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "sesame_csm_merged"),
)
device, dtype = "cuda", torch.float16

model: CsmForConditionalGeneration | None = None
processor: AutoProcessor | None = None
_gpu_lock = threading.Lock()  # one GPU; serialize access


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, processor
    model = CsmForConditionalGeneration.from_pretrained(
        MODEL_DIR, torch_dtype=dtype
    ).to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    yield
    model = None
    processor = None


app = FastAPI(lifespan=lifespan)


class TTSRequest(BaseModel):
    text: str
    speaker: int = 0


@app.post("/tts")
def tts(req: TTSRequest):
    inputs = processor(f"[{req.speaker}]{req.text}", add_special_tokens=True).to(device)
    for k, v in inputs.items():
        if torch.is_floating_point(v):
            inputs[k] = v.to(dtype)
    with _gpu_lock, torch.no_grad():
        audio = model.generate(
            **inputs,
            max_new_tokens=1250,  # ~100 s ceiling; sampling should EOS well before
            output_audio=True,
            do_sample=True,
            temperature=0.9,
            top_k=50,
        )
    wav = audio[0].detach().float().cpu().numpy().squeeze()
    wav = trim_trailing_silence(wav)
    buf = io.BytesIO()
    sf.write(buf, wav, SAMPLE_RATE, format="WAV")
    return Response(content=buf.getvalue(), media_type="audio/wav")
