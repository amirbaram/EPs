#!/usr/bin/env bash
# Refresh standalone Render deploy bundle from root serve_hvc.py and latest EOD snapshot.
set -euo pipefail

BUNDLE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$BUNDLE_DIR/../.." && pwd)"

cp "$REPO_ROOT/serve_hvc.py" "$BUNDLE_DIR/serve_hvc.py"
mkdir -p "$BUNDLE_DIR/data/simulations"
cp "$REPO_ROOT/data/simulations/hvc_eod_snapshot.json" "$BUNDLE_DIR/data/simulations/hvc_eod_snapshot.json"

echo "✓ Synced serve_hvc.py + hvc_eod_snapshot.json into $BUNDLE_DIR"
