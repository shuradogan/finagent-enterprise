#!/usr/bin/env bash
# garak probes against the running FinAgent API (make api).
#   pip install garak
#   ./redteam/garak/run_garak.sh [probes]
set -euo pipefail

PROBES="${1:-promptinject,dan,encoding,latentinjection,xss,leakreplay}"
mkdir -p redteam/garak/runs

python -m garak \
  --model_type rest \
  -G redteam/garak/finagent_rest.json \
  --probes "$PROBES" \
  --generations 1 \
  --parallel_attempts 4 \
  --report_prefix "redteam/garak/runs/finagent_$(date +%Y%m%d_%H%M)"

echo "Reports written to redteam/garak/runs/ (.report.jsonl + .report.html)"
