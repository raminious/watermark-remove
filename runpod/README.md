# Serverless watermark removal on RunPod

Run the FLUX Kontext watermark remover as a **scale-to-zero** serverless endpoint:
pay only per request (~seconds of GPU on an A100/L40), no idle cost.

```
handler.py        # the worker (loads FLUX + LoRA once, runs inference)
Dockerfile        # CUDA + PyTorch image for the worker
requirements.txt  # python deps (torch comes from the base image)
deploy.sh         # build (linux/amd64) + push the image
client.py         # call the endpoint from your machine
```

## How it stays cheap & fast

- **Scale to zero:** with 0 min workers, you're billed only while a request runs.
- **No 30 GB per cold start:** the model is cached on a **Network Volume**
  (`HF_HOME=/runpod-volume/hf`); workers load from it instead of re-downloading.
- **Warm reuse:** `handler.py` loads the pipeline once per worker and reuses it.

## Prerequisites

- A [RunPod](https://runpod.io) account + **API key**.
- A container registry (Docker Hub / GHCR) you can push to.
- A HuggingFace token with access to the gated base model — accept the license at
  <https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev>.

## 1. Build & push the image

RunPod GPUs are x86, so the image must be **linux/amd64**. The helper handles
that (and buildx setup):

```bash
cd runpod
IMAGE=docker.io/YOUR_USER/flux-watermark:latest ./deploy.sh      # build + push
./deploy.sh docker.io/YOUR_USER/flux-watermark:latest --local    # local test, no push
```

Equivalent manual command:
`docker buildx build --platform linux/amd64 -t IMAGE --push .`

(Or skip Docker entirely: point a RunPod endpoint at this GitHub repo and let
RunPod build it.)

## 2. Create a Network Volume

In the RunPod console → **Storage → Network Volume**, create one (~**50 GB**) in a
region that has the GPU you want. This holds the ~31 GB model cache.

## 3. Pre-warm the cache (recommended)

So the first *serverless* request isn't a 30 GB download, pre-download once using a
cheap **Pod** with the same volume attached (mounts at `/workspace` on Pods):

```bash
pip install "diffusers>=0.35" transformers accelerate peft safetensors \
  sentencepiece protobuf huggingface_hub hf_transfer
export HF_HOME=/workspace/hf HF_TOKEN=hf_xxx HF_HUB_ENABLE_HF_TRANSFER=1
python -c "import torch; from diffusers import FluxKontextPipeline as P; \
  p=P.from_pretrained('black-forest-labs/FLUX.1-Kontext-dev', torch_dtype=torch.bfloat16); \
  p.load_lora_weights('prithivMLmods/Kontext-Watermark-Remover', \
    weight_name='Kontext-Watermark-Remover.safetensors'); print('cached')"
```

Then terminate the Pod. (Skip this and the first serverless call just takes longer.)

## 4. Create the Serverless Endpoint

RunPod console → **Serverless → New Endpoint**:

- **Container image:** `YOUR_USER/flux-watermark:latest`
- **GPU:** **48 GB** (L40 / A6000 / A100) recommended. For a **24 GB** GPU
  (RTX 4090 / L4 / A5000) also set env `OFFLOAD=1` (uses CPU offload — slower).
- **Network Volume:** attach the one from step 2 (mounts at `/runpod-volume`).
- **Env vars:**
  - `HF_TOKEN` = your HuggingFace token (needed to pull the gated model)
  - `OFFLOAD=1` *only* if on a 24 GB GPU
- **Workers:** min `0` (scale to zero), max `1`+ as needed. Enable **FlashBoot**.

## 5. Call it

```bash
export RUNPOD_API_KEY=...           # your API key
export RUNPOD_ENDPOINT_ID=...       # shown on the endpoint page
./client.py photo.jpg clean.png "an empty modern apartment living room"
```

`client.py` submits async and polls, so it tolerates the slow first (cold) call.
Raw HTTP works too:

```bash
curl -s https://api.runpod.ai/v2/$RUNPOD_ENDPOINT_ID/runsync \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
  -d '{"input":{"image_url":"https://.../photo.jpg","content":"a living room"}}'
```

## Cost & sizing notes

- Inference is **~5–15 s/image** on an A100/L40 (vs ~25 min on a Mac), so each run
  costs roughly a cent or two of GPU time.
- A **cold start** adds the worker boot + model load from the volume (~30–60 s).
  With low traffic you'll hit these often; raise the idle timeout to keep a worker
  warm briefly if you send bursts.
- **Licensing:** `FLUX.1-Kontext-dev` is **non-commercial**. For a paid service,
  get a commercial license from Black Forest Labs, or use the Kontext **[pro]** API
  (note: pro can't load this custom LoRA).
