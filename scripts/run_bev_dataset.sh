#!/usr/bin/env bash
# Export saved surface BEV datasets / 导出已保存的路面 BEV 数据集。
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
exec bash "$project_root/shared/scripts/run_vla.sh" -m tasks.nuscenes_sam3.python.bev_dataset "$@"
