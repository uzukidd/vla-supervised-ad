#!/usr/bin/env bash
# Default checkpoint preview / 默认分割权重推理。
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
exec bash "$project_root/shared/scripts/run_vla.sh" "$project_root/scripts/infer_bevfusion_default.py" "$@"
