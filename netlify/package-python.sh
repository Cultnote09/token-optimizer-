#!/usr/bin/env bash
set -euo pipefail

work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
python -m pip install --target "$work/tools" 'uv==0.9.30'
uv="$work/tools/bin/uv"
export UV_PYTHON_INSTALL_DIR="$work/managed"
"$uv" python install 3.12
runtime=$("$uv" python find --managed-python 3.12)
mkdir -p "$work/bundle/python" "$work/bundle/app"
cp -a "$(dirname "$(dirname "$runtime")")/." "$work/bundle/python/"
"$uv" pip install --python "$runtime" --target "$work/bundle/packages" \
  --python-platform x86_64-manylinux_2_28 --only-binary :all: \
  -r netlify/python-requirements.txt

cp -R src token_enhancer_mvp configs webapp "$work/bundle/app/"
cp netlify/start-python.py "$work/bundle/app/"
find "$work/bundle" -type d -name __pycache__ -prune -exec rm -rf {} +
tar -czf netlify/python-runtime.tar.gz -C "$work/bundle" python packages app
