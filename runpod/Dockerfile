# FLUX Kontext watermark remover — RunPod Serverless worker.
# Weights are NOT baked in; they download once to the attached Network Volume
# (HF_HOME=/runpod-volume/hf) and are reused by every worker.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/runpod-volume/hf \
    HF_HUB_ENABLE_HF_TRANSFER=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY handler.py .

CMD ["python", "-u", "handler.py"]
