#!/usr/bin/env bash
# Source CANN, record hardware status and restrict one engine to an idle NPU.
set -euo pipefail
card="$1"
cpus="$2"
shift 2
source /usr/local/Ascend/cann/set_env.sh
status="$(npu-smi info)"
printf '%s\n' "$status"
NPU_STATUS="$status" python3 - "$card" <<'PY'
import os, re, sys
card = int(sys.argv[1])
s = os.environ["NPU_STATUS"]
ok = re.search(rf"^\|\s*{card}\s+910B2C\s*\|\s*OK\s*\|",s,re.M)
idle = re.search(rf"No running processes found in NPU {card}\s*\|",s)
if not (ok and idle):
    raise SystemExit(f"Card {card} is busy or unhealthy")
PY
export ASCEND_RT_VISIBLE_DEVICES="$card"
export PYTHONPATH="$PWD/upstream/vllm-ascend:$PWD:${PYTHONPATH:-}"
export VLLM_BATCH_INVARIANT=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec taskset -c "$cpus" .venv/bin/python "$@"
