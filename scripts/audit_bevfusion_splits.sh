#!/usr/bin/env bash
# Audit official scene splits / 核验官方场景划分。
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$project_root"
exec bash "$project_root/shared/scripts/run_vla.sh" "$project_root/scripts/audit_bevfusion_splits.py" "$@"
