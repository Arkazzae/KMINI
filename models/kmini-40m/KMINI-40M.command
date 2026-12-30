#!/bin/zsh
set -eu
base="${0:A:h}"
for runner in "$base/.venv/bin/python" "${VIRTUAL_ENV:-/nonexistent}/bin/python" python3.12 python3; do
    if command -v "$runner" >/dev/null 2>&1 && "$runner" -I -B -c "import sys; assert sys.version_info >= (3,12); import torch, numpy, safetensors, tokenizers" >/dev/null 2>&1; then
        exec "$runner" -I -B "$base/console.py" "$@"
    fi
done
echo "Install Python 3.12 and the packages in requirements.txt as described in README.md." >&2
exit 1
