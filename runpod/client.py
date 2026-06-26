#!/usr/bin/env python
"""Call the RunPod Serverless watermark-remover endpoint.

Uses the async /run + /status flow so it tolerates cold starts (the first call
on a fresh worker downloads the model and can take several minutes).

Env:
    RUNPOD_API_KEY        your RunPod API key
    RUNPOD_ENDPOINT_ID    the serverless endpoint id

Usage:
    ./client.py input.jpg out.png "an empty apartment living room"
"""

import base64
import os
import sys
import time
import urllib.request
import json

API_KEY = os.environ["RUNPOD_API_KEY"]
ENDPOINT = os.environ["RUNPOD_ENDPOINT_ID"]
BASE = f"https://api.runpod.ai/v2/{ENDPOINT}"


def _post(path, payload):
    req = urllib.request.Request(
        f"{BASE}/{path}",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {API_KEY}",
                 "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def _get(path):
    req = urllib.request.Request(
        f"{BASE}/{path}", headers={"Authorization": f"Bearer {API_KEY}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def main():
    if len(sys.argv) < 3:
        print("usage: client.py <input> <output> [content]", file=sys.stderr)
        sys.exit(1)
    inp, outp = sys.argv[1], sys.argv[2]
    content = sys.argv[3] if len(sys.argv) > 3 else "a photo"

    with open(inp, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()

    job = _post("run", {"input": {"image": b64, "content": content}})
    job_id = job["id"]
    print(f"submitted job {job_id}; polling (first run can take minutes)...")

    while True:
        s = _get(f"status/{job_id}")
        status = s.get("status")
        if status == "COMPLETED":
            out = s["output"]
            if "error" in out:
                sys.exit(f"worker error: {out['error']}")
            with open(outp, "wb") as f:
                f.write(base64.b64decode(out["image"]))
            print(f"done in {out.get('seconds','?')}s -> {outp} "
                  f"({out.get('width')}x{out.get('height')})")
            return
        if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            sys.exit(f"job {status}: {s}")
        time.sleep(3)


if __name__ == "__main__":
    main()
