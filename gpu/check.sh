#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python="$PWD/gpu/.venv/bin/python"

if [ ! -x "$python" ]; then
    echo "Run uv sync --project gpu --locked on Linux first." >&2
    exit 1
fi
if [ ! -s local/WiLoR/mano_data/MANO_RIGHT.pkl ]; then
    echo "Place your licensed MANO_RIGHT.pkl in local/WiLoR/mano_data/ first." >&2
    exit 1
fi

"$python" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU available. Run this check on an NVIDIA GPU machine.")
torch.ones(1, device="cuda").item()
print(torch.cuda.get_device_name())
PY

"$python" scripts/setup.py --wilor
out=$(mktemp -d "$PWD/local/runs/wilor.XXXXXX")
cd local/WiLoR
export PYGLET_HEADLESS=true PYOPENGL_PLATFORM=egl
export YOLO_CONFIG_DIR="$out" YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
"$python" demo.py --img_folder demo_img --file_type test1.jpg \
    --out_folder "$out" --save_mesh

# The demo skips undetected hands and can exit successfully without an image.
if [ ! -s "$out/test1.jpg" ] || [ ! -s "$out/test1_0.obj" ]; then
    echo "Missing overlay or mesh in $out" >&2
    exit 1
fi
echo "Inspect the hand overlay in $out/test1.jpg"
