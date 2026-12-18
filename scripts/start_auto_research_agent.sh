#!/usr/bin/env bash
# Trusted operator launcher; no arbitrary Codex configuration/command passthrough.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export PYTHONPATH="$PROJECT_ROOT"
study="$PROJECT_ROOT/runtime/fair-campaign"
if [[ -n "${RAX_FAIR_IDLE_CONDITION:-}" && ( -f "$study/author-context-policy.json" || -d "$study/author-context" ) ]]; then
    exec "$PROJECT_ROOT/runtime/envs/host/bin/python" "$SCRIPT_DIR/libero_fair_campaign.py" exec-serial-author "$@"
fi
exec "$PROJECT_ROOT/runtime/envs/host/bin/python" -m harness.codex_cli.auto_research "$@"
