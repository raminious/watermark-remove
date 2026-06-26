#!/usr/bin/env python
"""Premium watermark removal with FLUX.1-Kontext + a watermark-remover LoRA.

This is the highest-quality, fully-automatic path (detects and removes the
watermark from the prompt alone — no box or mask). It is intentionally SEPARATE
from the main `watermark-remover` CLI because FLUX needs a much newer `diffusers`
than IOPaint pins, so it runs in its own `venv-flux`:

    python3.11 -m venv venv-flux
    ./venv-flux/bin/pip install "diffusers>=0.35" transformers accelerate peft \
        safetensors sentencepiece protobuf torch torchvision pillow huggingface_hub

Requires a HuggingFace token with access to the (gated) base model — accept the
license once at https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev and
run `huggingface-cli login`.

Usage:
    ./venv-flux/bin/python flux_remove.py -i examples/test.jpg -o clean.png

Cost: ~31 GB model download (first run, cached), and it is SLOW on Apple MPS
(~20-30 min/image with CPU offload). On a CUDA GPU it is far faster.
"""

from __future__ import annotations

import argparse
import math
import time

import torch
from diffusers import FluxKontextPipeline
from PIL import Image

BASE_MODEL = "black-forest-labs/FLUX.1-Kontext-dev"
LORA_REPO = "prithivMLmods/Kontext-Watermark-Remover"
LORA_FILE = "Kontext-Watermark-Remover.safetensors"

# The LoRA's trained instruction (from its model card).
INSTRUCTION = (
    "remove any watermark text or logos from the image while preserving the "
    "background, texture, lighting, and overall realism. Ensure the edited areas "
    "blend seamlessly with surrounding details, leaving no visible traces of "
    "watermark removal."
)


def target_dims(w: int, h: int, max_area: int = 1024 * 1024) -> tuple[int, int]:
    """Largest size that keeps the aspect ratio, caps area ~1MP, /16-aligned."""
    scale = min(1.0, math.sqrt(max_area / (w * h)))
    tw = max(16, round(w * scale / 16) * 16)
    th = max(16, round(h * scale / 16) * 16)
    return tw, th


def pick_device(preferred: str) -> str:
    if preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser(description="FLUX Kontext watermark remover")
    ap.add_argument("-i", "--image", required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--content", default="a photo",
                    help="Short description of the image to preserve its content.")
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    args = ap.parse_args()

    device = pick_device(args.device)
    prompt = f"{args.content}, {INSTRUCTION}"
    t0 = time.time()

    print(f"loading {BASE_MODEL} (first run downloads ~31GB)...", flush=True)
    pipe = FluxKontextPipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(LORA_REPO, weight_name=LORA_FILE, adapter_name="wm")
    pipe.set_adapters(["wm"], adapter_weights=[args.lora_scale])
    if device in ("mps", "cuda"):
        try:
            pipe.enable_model_cpu_offload(device=device)  # memory-safe
        except TypeError:
            pipe = pipe.to(device)
    print(f"pipeline ready in {time.time() - t0:.0f}s", flush=True)

    img = Image.open(args.image).convert("RGB")
    w, h = img.size
    tw, th = target_dims(w, h)
    print(f"input {img.size}; generating at {tw}x{th}, {args.steps} steps...", flush=True)

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    out = pipe(image=img, prompt=prompt, width=tw, height=th,
               guidance_scale=args.guidance, num_inference_steps=args.steps,
               generator=gen).images[0]

    if out.size != (w, h):  # restore exact original dimensions
        out = out.resize((w, h), Image.LANCZOS)
    out.save(args.output)
    print(f"DONE in {time.time() - t0:.0f}s -> {args.output} {out.size}", flush=True)


if __name__ == "__main__":
    main()
