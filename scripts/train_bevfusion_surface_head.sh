#!/usr/bin/env bash
# Train four-class map head / 训练四类地图任务头。
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
exec bash "$project_root/shared/scripts/run_vla.sh" "$project_root/scripts/train_bevfusion_surface_head.py" "$@"
