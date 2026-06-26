#!/usr/bin/env bash
# deploy.sh — build the RunPod worker image (linux/amd64) and push it.
#
# Set the image name (registry/name:tag) via env or arg:
#   IMAGE=docker.io/youruser/flux-watermark:latest ./deploy.sh
#   ./deploy.sh docker.io/youruser/flux-watermark:latest
#
# Options:
#   --local   build only, don't push (local test build)
# Env: PLATFORM (default linux/amd64, since RunPod GPUs are x86)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLATFORM="${PLATFORM:-linux/amd64}"
PUSH=1
POS=()
for a in "$@"; do
  case "$a" in
    --local|--no-push) PUSH=0 ;;
    -h|--help) sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "unknown option: $a" >&2; exit 1 ;;
    *) POS+=("$a") ;;
  esac
done

IMAGE="${IMAGE:-${POS[0]:-}}"
if [[ -z "$IMAGE" ]]; then
  echo "error: no image name. Example:" >&2
  echo "  IMAGE=docker.io/you/flux-watermark:latest ./deploy.sh" >&2
  echo "  ./deploy.sh docker.io/you/flux-watermark:latest" >&2
  exit 1
fi

if ! docker buildx version >/dev/null 2>&1; then
  echo "error: docker buildx not available — enable Docker Buildx and retry." >&2
  exit 1
fi
docker buildx inspect >/dev/null 2>&1 || docker buildx create --use >/dev/null

OUT="--push"; [[ "$PUSH" -eq 0 ]] && OUT="--load"
echo ">> building $IMAGE for $PLATFORM ($([[ $PUSH -eq 1 ]] && echo 'build + push' || echo 'local build'))"
exec docker buildx build --platform "$PLATFORM" -t "$IMAGE" $OUT "$DIR"
