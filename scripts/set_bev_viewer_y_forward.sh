#!/usr/bin/env bash
# Display-only +Y-forward correction / 仅修正+Y车头显示。
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
exec bash "$project_root/shared/scripts/run_vla.sh" "$project_root/scripts/set_bev_viewer_y_forward.py" "$@"
