# watermark-remover (FLUX)

Remove watermarks from images with **FLUX.1-Kontext** + a watermark-remover
**LoRA** — a model trained end-to-end for watermark removal (the same approach
as [watermarkremover.io](https://www.watermarkremover.io/)). It detects *and*
removes the watermark from a text prompt alone — **no box, no mask** — and
handles faint, semi-transparent watermarks at full resolution.

## Requirements

- **Python 3.10–3.12** (3.11 recommended).
- **~24 GB+ RAM** (64 GB recommended). A CUDA GPU is optional but *much* faster
  than Apple MPS.
- A HuggingFace account with access to the gated base model
  ([FLUX.1-Kontext-dev]) — accept its license once, then `huggingface-cli login`.

## Setup (venv is mandatory)

```bash
python3.11 -m venv venv-flux
./venv-flux/bin/pip install --upgrade pip
./venv-flux/bin/pip install -r requirements-flux.txt

# accept the license at https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev
./venv-flux/bin/huggingface-cli login
```

## Usage

```bash
./flux-clean photo.jpg                                    # -> photo_clean.png
./flux-clean photo.jpg out.png --content "a living room"
./flux-clean -i photo.jpg -o out.png                      # flag style also works
```

Or call the script directly:

```bash
./venv-flux/bin/python flux_remove.py -i photo.jpg -o clean.png \
    --content "an empty modern apartment living room with wooden floor and windows"
```

`--content` is a short description of the image; it helps FLUX preserve the
scene while erasing the watermark.

**Options:** `--steps` (default 28), `--guidance` (2.5), `--lora-scale` (1.0),
`--seed` (42), `--device` (`auto`/`cuda`/`mps`/`cpu`).

## Costs

- **~31 GB** model download on first run (cached in `~/.cache/huggingface`).
- **Slow on Apple MPS** — ~20–30 min/image with CPU offload. Fast on a CUDA GPU.

## Deploy it on a GPU

- **Serverless / pay-per-use** (~5–15 s/image, scale-to-zero): RunPod Serverless —
  see [`runpod/`](runpod/) for a handler, Dockerfile, client, and guide.
- **Your own GPU server** (e.g. a bare-metal VPS with 2× RTX 4090): a FastAPI
  service with fp8 quantization and one worker per GPU — see [`selfhost/`](selfhost/).

## Files

| File | Purpose |
|------|---------|
| [`flux_remove.py`](flux_remove.py) | The remover (loads FLUX + LoRA, runs inference). |
| [`flux-clean`](flux-clean) | Convenience wrapper (`./flux-clean photo.jpg`). |
| [`requirements-flux.txt`](requirements-flux.txt) | Python dependencies. |
| [`uninstall.sh`](uninstall.sh) | Free disk by removing the model cache. |

## Freeing disk space

The models live in `~/.cache` (not in the project), and FLUX is ~31 GB. When
you're done:

```bash
./uninstall.sh --dry-run   # show what would be freed (no deletion)
./uninstall.sh             # list sizes, then confirm
./uninstall.sh -y          # delete without prompting
./uninstall.sh --venvs     # also remove ./venv-flux
```

Anything removed re-downloads automatically on next use.

## License

MIT for this wrapper. [FLUX.1-Kontext-dev] and the
[`Kontext-Watermark-Remover`] LoRA carry their own licenses.

[FLUX.1-Kontext-dev]: https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev
[`Kontext-Watermark-Remover`]: https://huggingface.co/prithivMLmods/Kontext-Watermark-Remover
