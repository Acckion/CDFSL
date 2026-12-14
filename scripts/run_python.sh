#!/usr/bin/env bash
set -euo pipefail
CDFSL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CDFSL_PYTHON="$CDFSL_ROOT/.conda/envs/cdfsl/bin/python"
if [ ! -x "$CDFSL_PYTHON" ]; then
    CDFSL_PYTHON="$CDFSL_ROOT/.venv/bin/python"
fi
exec env -u LD_LIBRARY_PATH -u CUDA_HOME -u CUDA_PATH "$CDFSL_PYTHON" "$@"
