#!/usr/bin/env bash
# Fast parallel gate for EPs repository: byte-compile active modules + run active regression tests.
# Usage:
#   bash scripts/check.sh                # Fast parallel gate (excludes unused 8782/8783/8785/8790 & ML-only tests)
#   bash scripts/check.sh --full         # Full parallel gate (includes legacy apps & ML tests)
#   bash scripts/check.sh --list         # Print selected compile modules and test files without running tests
#   bash scripts/check.sh tests/test_x.py [tests/test_y.py ...]  # Run targeted test file(s)
#   JOBS=4 bash scripts/check.sh         # Override parallel worker count
set -euo pipefail

cd "$(dirname "$0")/.."
PY="$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)"

FULL_MODE=0
LIST_ONLY=0
TARGETS=()

for arg in "$@"; do
  case "$arg" in
    --full)
      FULL_MODE=1
      ;;
    --list)
      LIST_ONLY=1
      ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *)
      TARGETS+=("$arg")
      ;;
  esac
done

export EPs_FULL_MODE="$FULL_MODE"
export EPs_LIST_ONLY="$LIST_ONLY"
export EPs_TARGETS_JSON="$("$PY" -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "${TARGETS[@]+"${TARGETS[@]}"}")"

echo "▸ py_compile & test runner"
"$PY" - <<'PYEOF'
import concurrent.futures
import json
import os
import py_compile
import subprocess
import sys
import time
from pathlib import Path

full_mode = os.environ.get("EPs_FULL_MODE") == "1"
list_only = os.environ.get("EPs_LIST_ONLY") == "1"
explicit_targets = json.loads(os.environ.get("EPs_TARGETS_JSON", "[]"))

CORE_MODULES = [
    "serve_orchestrator.py",
    "serve_rs.py",
    "serve_optimized_ep.py",
    "serve_watchlist.py",
    "serve_lbr.py",
    "serve_luk.py",
    "serve_custom_scanner.py",
    "serve_themes.py",
    "serve_cot.py",
    "serve_hvc.py",
    "serve_setups.py",
    "serve_bookmap.py",
    "bookmap/__init__.py",
    "bookmap/config.py",
    "bookmap/protocol.py",
    "bookmap/book_state.py",
    "bookmap/detectors.py",
    "bookmap/recorder.py",
    "bookmap/replay_engine.py",
    "bookmap/ib_data_client.py",
    "bookmap/ib_exec_client.py",
    "bookmap/schwab_data_client.py",
    "bookmap/eps_levels.py",
    "bookmap/zones.py",
    "bookmap/pivot_zones.py",
    "analyze_bookmap_edge.py",
    "serve_live_charts.py",
    "live_charts/__init__.py",
    "live_charts/watchlist_store.py",
    "live_charts/bar_cache.py",
    "live_charts/rvol_engine.py",
    "live_charts/indicator_store.py",
    "live_charts/pine_indicators.py",
    "live_charts/alerts_engine.py",
    "live_charts/ib_watchlist_client.py",
    "follow_through_engine.py",
    "environment_playbook.py",
    "lbr/lbr_shannon_engine.py",
    "luk/martin_luk_engine.py",
    "build_luk_watchlists.py",
    "custom_scanner_engine.py",
    "contraction_engine.py",
    "cot_engine.py",
    "breadth_engine.py",
    "hvc_screener.py",
    "build_rs_history.py",
    "update_rs_database.py",
    "daily_update.py",
    "trading_calendar.py",
    "scanner_core.py",
    "indicators.py",
    "dc_contractions.py",
    "swing_pivots.py",
    "swing_struct.py",
    "undercut_detectors.py",
    "undercut_follow_through_engine.py",
    "breakout_follow_through_engine.py",
    "drendel_gaps.py",
    "datastore.py",
    "labels.py",
    "thematic_engine.py",
    "tv_export.py",
    "generate_handbook_pdf.py",
]

LEGACY_MODULES = [
    "serve_ep.py",
    "serve_ep_tracker.py",
    "serve_qm.py",
    "serve_training_pivots.py",
    "serve_nq.py",
    "nq_auto_trader.py",
    "ep_ml_engine.py",
    "qm_ml_engine.py",
    "nq_ml_engine.py",
    "train_trendlab_pivot_models.py",
    "update_qm_database.py",
    "mine_qm_setups.py",
    "build_qm_strategy_dataset.py",
]

# Excluded in default fast gate (unused ports 8782/8783/8785/8790, NQ, or ML-heavy suites)
LEGACY_OR_ML_TESTS = {
    "test_qm_viewer.py",
    "test_climax_trailer.py",
    "test_annotations_and_ep_qualification.py",
    "test_reentry_emas.py",
    "test_ep_tracker_cache.py",
    "test_training_pivots.py",
    "test_nq_viewer.py",
    "test_next_bar_excursion.py",
    "test_forward_excursion_barrier.py",
    "test_watchlist_viewer.py",
}

compile_modules = list(CORE_MODULES) + (list(LEGACY_MODULES) if full_mode else [])

if explicit_targets:
    test_files = [Path(t) for t in explicit_targets]
else:
    all_tests = sorted(Path("tests").glob("test_*.py"))
    if full_mode:
        test_files = all_tests
    else:
        test_files = [p for p in all_tests if p.name not in LEGACY_OR_ML_TESTS]

if list_only:
    mode_label = "full" if full_mode else "fast"
    print(f"Mode: {mode_label}")
    print(f"Compile modules ({len(compile_modules)}):")
    for m in compile_modules:
        print(f"  - {m}")
    print(f"Test files ({len(test_files)}):")
    for p in test_files:
        print(f"  - {p}")
    sys.exit(0)

# 1. Byte-compile modules
bad = []
for f in compile_modules:
    try:
        py_compile.compile(f, doraise=True)
    except Exception as e:
        bad.append(str(e))
if bad:
    print("\n".join(bad))
    sys.exit(1)
print(f"  ok — {len(compile_modules)} EP modules compiled cleanly")

# 2. Verify explicit test files exist
missing = [str(p) for p in test_files if not p.exists()]
if missing:
    print(f"Missing test file(s): {', '.join(missing)}")
    sys.exit(1)

jobs_env = os.environ.get("JOBS")
workers = int(jobs_env) if jobs_env else min(8, os.cpu_count() or 4)
workers = max(1, min(workers, len(test_files) or 1))
mode_desc = "full" if full_mode else ("targeted" if explicit_targets else "fast")
print(f"▸ regression suite ({mode_desc}: {len(test_files)} file(s), {workers} worker(s))")


def run_test_file(path: Path):
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", str(path)],
        capture_output=True,
        text=True,
    )
    elapsed = time.time() - t0
    return path, proc.returncode, elapsed, proc.stdout, proc.stderr


t_suite = time.time()
results = []
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
    futures = [ex.submit(run_test_file, p) for p in test_files]
    for fut in concurrent.futures.as_completed(futures):
        path, rc, elapsed, out, err = fut.result()
        status = "PASS" if rc == 0 else "FAIL"
        print(f"  {status} ({elapsed:5.1f}s)  {path}", flush=True)
        results.append((path, rc, elapsed, out, err))

total_wall = time.time() - t_suite
failures = [r for r in results if r[1] != 0]

if failures:
    print("\n" + "=" * 78)
    print(f"FAILED TEST FILES ({len(failures)}/{len(results)}):")
    print("=" * 78)
    for path, rc, elapsed, out, err in sorted(failures, key=lambda x: str(x[0])):
        print(f"\n--- {path} (exit={rc}, {elapsed:.1f}s) ---")
        if out.strip():
            print(out.strip())
        if err.strip():
            print(err.strip())

slowest = sorted(results, key=lambda x: -x[2])[:5]
print("\nSlowest test files:")
for path, rc, elapsed, _, _ in slowest:
    print(f"  {elapsed:5.1f}s  {path}")

print(f"\nSummary: {len(results) - len(failures)}/{len(results)} files passed in {total_wall:.1f}s wall time")
if failures:
    sys.exit(1)
print("✓ EPs check passed")
PYEOF
