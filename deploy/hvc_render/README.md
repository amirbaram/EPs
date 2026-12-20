# EOD HVC Long Studio — Standalone Render Viewer Bundle

Minimal cloud-ready deployment for sharing the EOD High Volume Close (HVC) Long Studio viewer while keeping live scanning and full historical bar stores (`data/bars/`, `data/bars_15m/`) strictly on your local Mac.

## What's Inside
- `serve_hvc.py` — Standalone viewer + interactive 1D/5m LightweightCharts (fetches 1y daily & intraday 5m bars on demand via `yfinance`) + TradingView watchlist export + authenticated `/api/snapshot/upload`.
- `data/simulations/hvc_eod_snapshot.json` — Seed snapshot so the app displays data immediately on first boot.
- `render.yaml` / `requirements.txt` — Render Blueprint running `gunicorn`.
- `sync_bundle.sh` — Re-syncs `serve_hvc.py` and the latest local snapshot into this folder.

---

## 1. Deploy to Render (One-Time Setup)
Never deploy your full `EPs` repository to Render. Instead, push **only this folder** as a standalone repo (e.g. `hvc-studio-viewer`):

```bash
cd /path/to/EPs
bash deploy/hvc_render/sync_bundle.sh

cd deploy/hvc_render
git init
git add .
git commit -m "Initial EOD HVC Studio Render viewer"
# Push to a clean GitHub repo, then connect it in Render -> Blueprints (render.yaml)
```

### Environment Variables on Render
| Variable | Purpose |
|---|---|
| `HVC_READ_ONLY` | `"1"` (default in `render.yaml`) disables live scanning in the cloud UI (`POST /api/scan/start` returns `403`). |
| `HVC_UPLOAD_TOKEN` | Auto-generated secret bearer token required by `POST /api/snapshot/upload`. Copy it from Render -> Environment. |
| `HVC_ACCESS_PASSWORD` | Optional password gate for viewers via HTTP Basic Auth (leave empty for open link, or set any password; `/healthz` and `/api/snapshot/upload` stay accessible). |
| `HVC_SNAPSHOT_PATH` | Optional path if you attach a persistent Render Disk (e.g. `/var/data/hvc_eod_snapshot.json`) so pushed snapshots survive restarts. |

---

## 2. Daily Workflow (Mac Scans → Render Updates Live)
Set your Render URL and upload token in your local shell (or `~/.zshrc`):

```bash
export HVC_PUSH_URL="https://<your-render-app>.onrender.com"
export HVC_UPLOAD_TOKEN="<token-from-render-env>"
```

- **Run a fresh scan and push immediately to Render:**
  ```bash
  .venv/bin/python hvc_screener.py --save-snapshot --include-developing --top 50 --push-url "$HVC_PUSH_URL" --upload-token "$HVC_UPLOAD_TOKEN"
  ```
- **Push your most recent local snapshot without re-scanning:**
  ```bash
  .venv/bin/python hvc_screener.py --push-only
  ```
- **Automatic push from local UI (`8797`):** If `HVC_PUSH_URL` and `HVC_UPLOAD_TOKEN` are exported before starting `serve_hvc.py`, clicking **⚡ Scan Live** locally automatically pushes the updated snapshot to Render too.

## 3. Keeping Code in Sync
Whenever `serve_hvc.py` is updated in `EPs`, run:

```bash
bash deploy/hvc_render/sync_bundle.sh
```
Then commit and push from `deploy/hvc_render/`.
