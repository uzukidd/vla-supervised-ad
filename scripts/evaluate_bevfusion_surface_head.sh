#!/usr/bin/env bash
# Fixed-threshold validation / 固定阈值验证。
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
exec bash "$project_root/shared/scripts/run_vla.sh" "$project_root/scripts/evaluate_bevfusion_surface_head.py" "$@"
