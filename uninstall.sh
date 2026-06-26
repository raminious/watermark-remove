#!/usr/bin/env bash
# uninstall.sh — free disk by removing the model weights this project downloaded.
#
# Everything removed re-downloads automatically the next time you use it, so this
# is safe to run whenever you're done.
#
# Usage:
#   ./uninstall.sh              # list what would be freed, then confirm
#   ./uninstall.sh --dry-run    # just list, never delete
#   ./uninstall.sh -y           # delete without the confirmation prompt
#   ./uninstall.sh --venvs      # also remove ./venv-flux
set -euo pipefail

TORCH="$HOME/.cache/torch/hub/checkpoints"
HF="$HOME/.cache/huggingface/hub"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Leftover IOPaint/erase-model checkpoints (torch hub) from earlier — the FLUX
# path doesn't use these; listed so they get cleaned up too if present.
TORCH_FILES=(
  big-lama.pt                       # lama
  Places_512_FullData_G.pth         # mat
  places_512_G.pth                  # fcf
  migan_traced.pt                   # migan
  zits-wireframe-0717.pt zits-edge-line-0717.pt
  zits-structure-upsample-0717.pt zits-inpaint-0717.pt
)
# HuggingFace caches: the FLUX model + LoRA (current), plus earlier leftovers.
HF_DIRS=(
  models--corzent--yolo11x_watermark_detection     # `auto` detector
  models--black-forest-labs--FLUX.1-Kontext-dev    # FLUX (huge, ~31GB)
  models--prithivMLmods--Kontext-Watermark-Remover # FLUX watermark LoRA
  models--runwayml--stable-diffusion-inpainting    # SD diffusion (optional model)
  models--microsoft--Florence-2-large              # detection experiment
  models--foduucom--Watermark_Removal              # detection experiment
)
# NOTE: models--florence-community--Florence-2-large is intentionally NOT listed;
# it predates this project and may belong to your other tools.

DRY=0; YES=0; VENVS=0
for a in "$@"; do case "$a" in
  --dry-run) DRY=1 ;;
  -y|--yes) YES=1 ;;
  --venvs) VENVS=1 ;;
  -h|--help) sed -n '2,11p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "unknown option: $a" >&2; exit 1 ;;
esac; done

targets=()
for f in "${TORCH_FILES[@]}"; do [ -e "$TORCH/$f" ] && targets+=("$TORCH/$f"); done
for d in "${HF_DIRS[@]}";    do [ -e "$HF/$d" ]    && targets+=("$HF/$d");    done
if [ "$VENVS" -eq 1 ]; then
  for v in venv-flux; do [ -e "$DIR/$v" ] && targets+=("$DIR/$v"); done
fi

if [ ${#targets[@]} -eq 0 ]; then echo "Nothing to remove — caches already clear."; exit 0; fi

echo "Would free:"
total=0
for t in "${targets[@]}"; do
  kb=$(du -sk "$t" | cut -f1); total=$((total + kb))
  printf "  %7s MB  %s\n" "$((kb / 1024))" "$t"
done
printf "  --------\n  %7s MB total\n" "$((total / 1024))"

[ "$DRY" -eq 1 ] && exit 0
if [ "$YES" -ne 1 ]; then
  read -r -p "Delete all of the above? [y/N] " ans
  case "$ans" in [yY]*) ;; *) echo "Aborted."; exit 0 ;; esac
fi

for t in "${targets[@]}"; do rm -rf "$t"; done
printf "Done — freed ~%s MB. (Anything removed re-downloads on next use.)\n" "$((total / 1024))"
