#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
scratch="$(mktemp -d "${TMPDIR:-/tmp}/hypercancel-verify.XXXXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT

export TMPDIR="$scratch"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$scratch/uv-cache}"
export UV_PYTHON_INSTALL_DIR="$scratch/uv-python"
export UV_PROJECT_ENVIRONMENT="$scratch/.venv"
export CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# Build a wheel in the temporary checkout, leaving the source tree unchanged.
cp -- "$root"/{pyproject.toml,uv.lock,README.md,LICENSE} "$scratch/"
cp -R -- "$root/src" "$scratch/"
printf '== Install hypercancel ==\n'
if ! uv sync --project "$scratch" --python 3.11 --locked --no-editable; then
    printf 'FAIL: package setup; tests and demos did not run.\n' >&2
    exit 1
fi

printf '\n== Tests and demos (python -O) ==\n'
"$scratch/.venv/bin/python" -I -B -O -u - "$root" <<'PY'
from pathlib import Path
import sys
import unittest

root = Path(sys.argv[1])
suite = unittest.TestSuite([
    unittest.TestLoader().discover(str(root / "tests")),
    unittest.TestLoader().discover(str(root / "verify"), pattern="demo.py"),
])
result = unittest.TextTestRunner(verbosity=2).run(suite)
failed = len(result.failures) + len(result.errors)
passed = result.testsRun - failed
print(f"PASS: {passed} | FAIL: {failed}")
sys.exit(not result.wasSuccessful())
PY
