#!/bin/bash
echo "Waiting for build_rolling_dataset..."
wait $(pgrep -f "build_rolling_dataset.py")
echo "Training ordinal model..."
.venv/bin/python train_ordinal_xgboost.py
echo "Training advanced exits..."
.venv/bin/python train_advanced_exits.py
echo "Restarting servers..."
kill -9 $(lsof -t -i:8782) $(lsof -t -i:8783) 2>/dev/null || true
.venv/bin/python serve_ep.py &
.venv/bin/python serve_ep_tracker.py &
echo "Done!"
