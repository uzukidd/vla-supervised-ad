#!/usr/bin/env bash
# Predict using trained surface head / 使用已训练四类头推理。
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
exec bash "$project_root/shared/scripts/run_vla.sh" "$project_root/scripts/infer_bevfusion_surface_head.py" "$@"
