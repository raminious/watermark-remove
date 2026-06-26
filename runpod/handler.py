"""RunPod Serverless handler — FLUX.1-Kontext + watermark-remover LoRA.

The model is loaded once per worker (cold start) and reused for every request a
warm worker handles. Weights are cached on the attached Network Volume
(HF_HOME=/runpod-volume/hf) so workers don't re-download ~30 GB each time.

Request:  {"input": {"image": "<base64>" | "image_url": "...",
                      "content": "a living room", "steps": 28,
                      "guidance": 2.5, "seed": 42}}
Response: {"image": "<base64 PNG>", "width": W, "height": H, "seconds": T}
"""

import base64
import io
import math
import os
import time
import urllib.request

import torch
from diffusers import FluxKontextPipeline
from PIL import Image

import runpod

BASE_MODEL = "black-forest-labs/FLUX.1-Kontext-dev"
LORA_REPO = "prithivMLmods/Kontext-Watermark-Remover"
LORA_FILE = "Kontext-Watermark-Remover.safetensors"
INSTRUCTION = (
    "remove any watermark text or logos from the image while preserving the "
    "background, texture, lighting, and overall realism. Ensure the edited areas "
    "blend seamlessly with surrounding details, leaving no visible traces of "
    "watermark removal."
)

_PIPE = None


def get_pipe():
    """Load FLUX + LoRA once per worker and cache it."""
    global _PIPE
    if _PIPE is not None:
        return _PIPE
    t0 = time.time()
    pipe = FluxKontextPipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(LORA_REPO, weight_name=LORA_FILE, adapter_name="wm")
    pipe.set_adapters(["wm"], adapter_weights=[1.0])
    if os.environ.get("OFFLOAD") == "1":
        pipe.enable_model_cpu_offload()      # for 24 GB GPUs (slower)
    else:
        pipe.to("cuda")                       # needs ~40 GB VRAM, fastest
    print(f"[handler] pipeline ready in {time.time() - t0:.0f}s", flush=True)
    _PIPE = pipe
    return _PIPE


def _load_image(inp) -> Image.Image:
    if inp.get("image_url"):
        with urllib.request.urlopen(inp["image_url"], timeout=60) as r:
            data = r.read()
    elif inp.get("image"):
        s = inp["image"]
        if s.startswith("data:"):
            s = s.split(",", 1)[1]
        data = base64.b64decode(s)
    else:
        raise ValueError("provide 'image' (base64) or 'image_url'")
    return Image.open(io.BytesIO(data)).convert("RGB")


def _target_dims(w, h, max_area=1024 * 1024):
    scale = min(1.0, math.sqrt(max_area / (w * h)))
    return max(16, round(w * scale / 16) * 16), max(16, round(h * scale / 16) * 16)


def handler(event):
    try:
        inp = event.get("input") or {}
        img = _load_image(inp)
        content = inp.get("content", "a photo")
        steps = int(inp.get("steps", 28))
        guidance = float(inp.get("guidance", 2.5))
        seed = int(inp.get("seed", 42))

        pipe = get_pipe()
        w, h = img.size
        tw, th = _target_dims(w, h)
        gen = torch.Generator(device="cpu").manual_seed(seed)

        t0 = time.time()
        out = pipe(
            image=img, prompt=f"{content}, {INSTRUCTION}", width=tw, height=th,
            guidance_scale=guidance, num_inference_steps=steps, generator=gen,
        ).images[0]
        if out.size != (w, h):
            out = out.resize((w, h), Image.LANCZOS)

        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return {
            "image": base64.b64encode(buf.getvalue()).decode(),
            "width": w, "height": h, "seconds": round(time.time() - t0, 1),
        }
    except Exception as exc:  # surface errors to the caller instead of crashing
        return {"error": f"{type(exc).__name__}: {exc}"}


runpod.serverless.start({"handler": handler})
