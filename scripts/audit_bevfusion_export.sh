#!/usr/bin/env bash
# Audit an export without modifying it / 只读核验导出数据。
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$project_root/shared/scripts/run_vla.sh" "$project_root/scripts/audit_bevfusion_export.py" "$@"
