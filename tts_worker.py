# tts_worker.py — Python inference sidecar. One process, model pinned in VRAM.
import io, threading, torch, soundfile as sf
from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel
from transformers import CsmForConditionalGeneration, AutoProcessor
import os

MODEL_DIR = os.environ.get(
    "CSM_MODEL_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "sesame_csm_merged"),
)
device, dtype = "cuda", torch.float16

model = CsmForConditionalGeneration.from_pretrained(MODEL_DIR, torch_dtype=dtype).to(
    device
)
model.eval()
processor = AutoProcessor.from_pretrained(MODEL_DIR)
_gpu_lock = threading.Lock()  # one GPU; serialize access

app = FastAPI()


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
            **inputs, max_new_tokens=600, output_audio=True, do_sample=False
        )
    wav = audio[0].detach().float().cpu().numpy().squeeze()
    buf = io.BytesIO()
    sf.write(buf, wav, 24000, format="WAV")
    return Response(content=buf.getvalue(), media_type="audio/wav")
