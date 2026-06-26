# Self-host on a bare-metal VPS (2× RTX 4090)

Serve the FLUX Kontext watermark remover as an HTTP API. The plan that fits 24 GB
cards: **fp8 quantization** (~18 GB) with **one worker pinned per GPU**, so the
two 4090s handle two requests in parallel, load-balanced by nginx.

```
server.py         # FastAPI worker (one GPU each); fp8 by default
requirements.txt  # deps
run.sh            # launch one worker per GPU
```

> Why fp8: FLUX.1-Kontext in bf16 is ~34 GB and does **not** fit on a single
> 24 GB 4090. fp8 keeps near-bf16 quality and fits with room for activations.
> (Prefer full bf16? See "Alternative: shard across both GPUs" below.)

## 1. System prep (Ubuntu 22.04/24.04)

You only need the **NVIDIA driver** — PyTorch wheels bundle the CUDA runtime.

```bash
sudo ubuntu-drivers autoinstall   # or install a specific driver
sudo reboot
nvidia-smi                        # should list both 4090s
```

## 2. Project + environment

```bash
git clone <your-repo> watermark-remove && cd watermark-remove/selfhost
python3.11 -m venv ../venv-flux
source ../venv-flux/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124   # match your CUDA
pip install -r requirements.txt

# accept the license once at https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev
huggingface-cli login
```

Pre-download the weights so the first request isn't a 30 GB wait:

```bash
python -c "import torch; from diffusers import FluxKontextPipeline as P; \
  p=P.from_pretrained('black-forest-labs/FLUX.1-Kontext-dev', torch_dtype=torch.bfloat16); \
  p.load_lora_weights('prithivMLmods/Kontext-Watermark-Remover', \
    weight_name='Kontext-Watermark-Remover.safetensors'); print('cached')"
```

## 3. Run (one worker per GPU)

```bash
./run.sh                      # GPU0 -> :8001, GPU1 -> :8002
# GPUS=0 ./run.sh             # single worker on GPU0
```

Check and call:

```bash
curl localhost:8001/health
curl -s localhost:8001/remove -H 'Content-Type: application/json' \
  -d "{\"image\":\"$(base64 -w0 photo.jpg)\",\"content\":\"a living room\"}" \
  | python -c 'import sys,json,base64;open("clean.png","wb").write(base64.b64decode(json.load(sys.stdin)["image"]))'
```

(The repo's [`runpod/client.py`](../runpod/client.py) also works — point it at your URL.)

## 4. Load-balance the two workers (nginx)

```nginx
# /etc/nginx/sites-available/watermark
upstream watermark { least_conn; server 127.0.0.1:8001; server 127.0.0.1:8002; }
server {
    listen 80;
    client_max_body_size 25m;               # allow big base64 images
    location / {
        proxy_pass http://watermark;
        proxy_read_timeout 300s;            # FLUX takes tens of seconds
    }
}
```

```bash
sudo ln -s /etc/nginx/sites-available/watermark /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx     # now hit http://SERVER_IP/remove
```

## 5. Keep it running (systemd)

```ini
# /etc/systemd/system/watermark.service
[Unit]
Description=watermark-remover API (2x4090)
After=network.target

[Service]
User=ubuntu
WorkingDirectory=/home/ubuntu/watermark-remove/selfhost
Environment=PYTHON=/home/ubuntu/watermark-remove/venv-flux/bin/python
Environment=HF_HOME=/home/ubuntu/.cache/huggingface
ExecStart=/usr/bin/env bash run.sh
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now watermark
journalctl -u watermark -f      # logs
```

## Performance & tuning

- Each fp8 worker uses **~18 GB** VRAM — watch `nvidia-smi` to confirm headroom.
- Expect **~15–40 s/image** at 1024 px on a 4090 (28 steps). Lower `steps` for speed.
- Two workers = **two concurrent** requests; more traffic → put a queue in front.

## Alternative: shard one model across both GPUs (full bf16)

Best quality, but **one request at a time** (both GPUs serve a single inference).
Replace `build_pipeline()` so the transformer is split over the two cards:

```python
from diffusers import FluxTransformer2DModel, FluxKontextPipeline
transformer = FluxTransformer2DModel.from_pretrained(
    BASE_MODEL, subfolder="transformer", torch_dtype=torch.bfloat16,
    device_map="auto", max_memory={0: "22GiB", 1: "22GiB"})
pipe = FluxKontextPipeline.from_pretrained(BASE_MODEL, transformer=transformer,
                                           torch_dtype=torch.bfloat16)
pipe.load_lora_weights(LORA_REPO, weight_name=LORA_FILE); pipe.set_adapters(["default_0"])
pipe.enable_model_cpu_offload()   # places the remaining encoders/VAE
```

Then run a **single** worker (`GPUS=0 ./run.sh` won't apply — just `python server.py`
with both GPUs visible) and skip nginx.

## Licensing

`FLUX.1-Kontext-dev` is **non-commercial**. For a paid service, get a commercial
license from Black Forest Labs (the Kontext [pro] API can't load this LoRA).
