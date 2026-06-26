"""Self-hosted FLUX Kontext watermark-removal API (one worker = one GPU).

Pin a worker to a GPU with CUDA_VISIBLE_DEVICES (see run.sh), so each worker
sees its card as cuda:0. On a 24 GB card (RTX 4090) keep QUANT=fp8 — the full
bf16 pipeline (~34 GB) does not fit otherwise.

Env:
    QUANT   fp8 (default, fits 24 GB) | none (needs ~40 GB VRAM, e.g. sharded)
    PORT    default 8000

Endpoints:
    GET  /health
    POST /remove   {"image": "<b64>" | "image_url": "...", "content": "...",
                    "steps": 28, "guidance": 2.5, "seed": 42}
                -> {"image": "<b64 PNG>", "width": W, "height": H, "seconds": T}
"""

import base64
import io
import math
import os
import time
import urllib.request
from typing import Optional

import torch
import uvicorn
from diffusers import FluxKontextPipeline
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel

BASE_MODEL = "black-forest-labs/FLUX.1-Kontext-dev"
LORA_REPO = "prithivMLmods/Kontext-Watermark-Remover"
LORA_FILE = "Kontext-Watermark-Remover.safetensors"
INSTRUCTION = (
    "remove any watermark text or logos from the image while preserving the "
    "background, texture, lighting, and overall realism. Ensure the edited areas "
    "blend seamlessly with surrounding details, leaving no visible traces of "
    "watermark removal."
)
QUANT = os.environ.get("QUANT", "fp8")


def build_pipeline():
    pipe = FluxKontextPipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(LORA_REPO, weight_name=LORA_FILE, adapter_name="wm")
    pipe.set_adapters(["wm"], adapter_weights=[1.0])

    if QUANT == "fp8":
        # Merge the LoRA into the transformer, then quantize weights to fp8 so the
        # whole pipeline fits in ~18 GB (RTX 4090).
        from optimum.quanto import freeze, qfloat8, quantize

        pipe.fuse_lora(lora_scale=1.0)
        quantize(pipe.transformer, weights=qfloat8)
        freeze(pipe.transformer)
        quantize(pipe.text_encoder_2, weights=qfloat8)  # T5
        freeze(pipe.text_encoder_2)

    pipe.to("cuda")
    return pipe


PIPE = build_pipeline()
app = FastAPI(title="watermark-remover")


class Req(BaseModel):
    image: Optional[str] = None
    image_url: Optional[str] = None
    content: str = "a photo"
    steps: int = 28
    guidance: float = 2.5
    seed: int = 42


def _load(req: Req) -> Image.Image:
    if req.image_url:
        with urllib.request.urlopen(req.image_url, timeout=60) as r:
            data = r.read()
    elif req.image:
        s = req.image.split(",", 1)[1] if req.image.startswith("data:") else req.image
        data = base64.b64decode(s)
    else:
        raise ValueError("provide 'image' (base64) or 'image_url'")
    return Image.open(io.BytesIO(data)).convert("RGB")


def _dims(w, h, max_area=1024 * 1024):
    scale = min(1.0, math.sqrt(max_area / (w * h)))
    return max(16, round(w * scale / 16) * 16), max(16, round(h * scale / 16) * 16)


@app.get("/health")
def health():
    return {"ok": True, "gpu": torch.cuda.get_device_name(0), "quant": QUANT}


@app.post("/remove")
def remove(req: Req):
    try:
        img = _load(req)
        w, h = img.size
        tw, th = _dims(w, h)
        gen = torch.Generator(device="cpu").manual_seed(req.seed)
        t0 = time.time()
        out = PIPE(
            image=img, prompt=f"{req.content}, {INSTRUCTION}", width=tw, height=th,
            guidance_scale=req.guidance, num_inference_steps=req.steps, generator=gen,
        ).images[0]
        if out.size != (w, h):
            out = out.resize((w, h), Image.LANCZOS)
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return {"image": base64.b64encode(buf.getvalue()).decode(),
                "width": w, "height": h, "seconds": round(time.time() - t0, 1)}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
