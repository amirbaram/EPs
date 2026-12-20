"""Non-blocking asynchronous Parquet session recorder for L2 snapshots and trades."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import queue
import threading
from typing import Any, Dict, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq

from .config import SESSIONS_DIR
from .protocol import L2Snapshot, TradeTick


class SessionRecorder:
    """Buffers L2 and trade events in a bounded queue and flushes to Parquet on a writer thread.

    Callbacks calling `record_l2` or `record_trade` never perform disk I/O and never block.
    """

    def __init__(
        self,
        out_dir: Path = SESSIONS_DIR,
        flush_every: int = 250,
        max_queue_size: int = 100_000,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.flush_every = int(flush_every)
        self.enabled: bool = False
        self._q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=max_queue_size)
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.l2_written: int = 0
        self.trades_written: int = 0
        self.dropped: int = 0
        self.session_tag: str = ""

    def start(self, session_tag: Optional[str] = None) -> None:
        if self.enabled:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.session_tag = session_tag or dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self._stop.clear()
        self.enabled = True
        self._thread = threading.Thread(target=self._writer_loop, name="bookmap-parquet-writer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self.enabled:
            return
        self.enabled = False
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None

    def record_l2(self, snap: L2Snapshot) -> None:
        if not self.enabled:
            return
        rec = {
            "kind": "l2",
            "ts_ns": snap.ts_ns,
            "symbol": snap.symbol,
            "source": snap.source,
            "bbo_bid": snap.bbo_bid,
            "bbo_ask": snap.bbo_ask,
            "bids_json": json.dumps([[l.price, l.size] for l in snap.bids]),
            "asks_json": json.dumps([[l.price, l.size] for l in snap.asks]),
        }
        try:
            self._q.put_nowait(rec)
        except queue.Full:
            self.dropped += 1

    def record_trade(self, tick: TradeTick) -> None:
        if not self.enabled:
            return
        rec = {
            "kind": "trade",
            "ts_ns": tick.ts_ns,
            "symbol": tick.symbol,
            "source": tick.source,
            "price": tick.price,
            "size": tick.size,
            "side": tick.side,
            "unreported": tick.unreported,
        }
        try:
            self._q.put_nowait(rec)
        except queue.Full:
            self.dropped += 1

    def status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "session_tag": self.session_tag,
            "out_dir": str(self.out_dir),
            "l2_written": self.l2_written,
            "trades_written": self.trades_written,
            "dropped": self.dropped,
            "queue_size": self._q.qsize(),
        }

    def list_sessions(self) -> List[Dict[str, Any]]:
        if not self.out_dir.exists():
            return []
        files = sorted(self.out_dir.glob("*.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)
        out: List[Dict[str, Any]] = []
        for p in files[:50]:
            out.append(
                {
                    "name": p.name,
                    "path": str(p),
                    "size_bytes": p.stat().st_size,
                    "modified": dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
                }
            )
        return out

    def _flush_batches(
        self,
        l2_buf: Dict[str, List[Dict[str, Any]]],
        tr_buf: Dict[str, List[Dict[str, Any]]],
    ) -> None:
        for sym, rows in list(l2_buf.items()):
            if not rows:
                continue
            path = self.out_dir / f"{sym}_{self.session_tag}_l2.parquet"
            tbl = pa.Table.from_pylist(rows)
            if path.exists():
                existing = pq.read_table(path)
                tbl = pa.concat_tables([existing, tbl])
            pq.write_table(tbl, path)
            self.l2_written += len(rows)
            rows.clear()

        for sym, rows in list(tr_buf.items()):
            if not rows:
                continue
            path = self.out_dir / f"{sym}_{self.session_tag}_trades.parquet"
            tbl = pa.Table.from_pylist(rows)
            if path.exists():
                existing = pq.read_table(path)
                tbl = pa.concat_tables([existing, tbl])
            pq.write_table(tbl, path)
            self.trades_written += len(rows)
            rows.clear()

    def _writer_loop(self) -> None:
        l2_buf: Dict[str, List[Dict[str, Any]]] = {}
        tr_buf: Dict[str, List[Dict[str, Any]]] = {}
        pending = 0
        while True:
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                if pending > 0:
                    self._flush_batches(l2_buf, tr_buf)
                    pending = 0
                if self._stop.is_set():
                    break
                continue

            if item is None:
                if pending > 0:
                    self._flush_batches(l2_buf, tr_buf)
                break

            kind = item.pop("kind")
            sym = item["symbol"]
            if kind == "l2":
                l2_buf.setdefault(sym, []).append(item)
            else:
                tr_buf.setdefault(sym, []).append(item)
            pending += 1

            if pending >= self.flush_every:
                self._flush_batches(l2_buf, tr_buf)
                pending = 0
