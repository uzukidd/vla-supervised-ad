#!/usr/bin/env bash
# Build offline val prediction viewer / 生成离线val预测查看器。
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
exec bash "$project_root/shared/scripts/run_vla.sh" "$project_root/scripts/build_bevfusion_val_viewer.py" "$@"
