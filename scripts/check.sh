#!/usr/bin/env bash
# Run from a checkout or an extracted source release, with the Python environment activated.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

bash scripts/publish.sh --check
python -m superml doctor
python -m superml benchmarks
python -m superml evidence --verify
python -m benchmarks.system.skill_audit
python -m superml demo "$work/demo" --isolation phases > "$work/first.json"
python -m superml demo "$work/demo" --isolation phases > "$work/resumed.json"
diff -u "$work/first.json" "$work/resumed.json"
cat "$work/first.json"
python -m superml audit "$work/demo/run"
python -m unittest discover -s benchmarks/system/tests
python -m unittest discover -s benchmarks/campaign/tests
