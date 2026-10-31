#!/usr/bin/env bash
# Cache frozen BEVFusion features / 缓存冻结主干特征。
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
exec bash "$project_root/shared/scripts/run_vla.sh" "$project_root/scripts/cache_bevfusion_surface_features.py" "$@"
