#!/usr/bin/env bash
# Fast offline gate for EPs repository: byte-compile core modules + run regression suite (tests/).
# Run after EVERY change. Exits non-zero on first failure.
set -euo pipefail

cd "$(dirname "$0")/.."
PY="$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)"

echo "▸ py_compile (EP core modules)"
"$PY" - <<'PYEOF'
import py_compile, sys
CORE_MODULES = [
    "serve_ep.py", "serve_ep_tracker.py", "serve_orchestrator.py", "serve_qm.py", "serve_rs.py", "serve_optimized_ep.py", "serve_watchlist.py", "serve_nq.py", "serve_training_pivots.py", "serve_lbr.py", "serve_luk.py", "serve_custom_scanner.py",
    "lbr/lbr_shannon_engine.py", "luk/martin_luk_engine.py", "build_luk_watchlists.py", "custom_scanner_engine.py",
    "train_trendlab_pivot_models.py", "build_rs_history.py", "update_rs_database.py", "update_qm_database.py", "mine_qm_setups.py", "daily_update.py", "trading_calendar.py",
    "ep_ml_engine.py", "qm_ml_engine.py", "nq_ml_engine.py", "nq_auto_trader.py", "build_qm_strategy_dataset.py", "scanner_core.py", "indicators.py", "dc_contractions.py",
    "datastore.py", "labels.py", "thematic_engine.py", "generate_handbook_pdf.py"
]
bad = []
for f in CORE_MODULES:
    try:
        py_compile.compile(f, doraise=True)
    except Exception as e:
        bad.append(str(e))
if bad:
    print("\n".join(bad))
    sys.exit(1)
print(f"  ok — {len(CORE_MODULES)} core EP modules compiled cleanly")
PYEOF

echo "▸ regression suite (tests/)"
"$PY" -m unittest discover -s tests -p 'test_*.py' -v

echo "✓ EPs check passed"
