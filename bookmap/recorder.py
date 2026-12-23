"""Non-blocking streaming Parquet session recorder for L2 snapshots, trades, and detector events."""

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
from .protocol import DetectorEvent, L2Snapshot, TradeTick

L2_SCHEMA = pa.schema([
    ("ts_ns", pa.int64()),
    ("symbol", pa.string()),
    ("source", pa.string()),
    ("bbo_bid", pa.float64()),
    ("bbo_ask", pa.float64()),
    ("bids_json", pa.string()),
    ("asks_json", pa.string()),
])

TRADE_SCHEMA = pa.schema([
    ("ts_ns", pa.int64()),
    ("symbol", pa.string()),
    ("source", pa.string()),
    ("price", pa.float64()),
    ("size", pa.float64()),
    ("side", pa.string()),
    ("unreported", pa.bool_()),
])

EVENT_SCHEMA = pa.schema([
    ("ts_ns", pa.int64()),
    ("symbol", pa.string()),
    ("event_type", pa.string()),
    ("price", pa.float64()),
    ("score", pa.int64()),
    ("bias", pa.string()),
    ("level_context", pa.string()),
    ("summary", pa.string()),
    ("metrics_json", pa.string()),
])


class SessionRecorder:
    """Buffers L2, trade, and detector events in a bounded queue and streams Parquet row-groups.

    Uses `pyarrow.parquet.ParquetWriter` for constant-time appends (no full-file rewrites),
    so multi-hour US RTH sessions can be recorded with zero impact on live execution.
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
        self.events_written: int = 0
        self.dropped: int = 0
        self.session_tag: str = ""
        self._l2_writers: Dict[str, pq.ParquetWriter] = {}
        self._tr_writers: Dict[str, pq.ParquetWriter] = {}
        self._ev_writers: Dict[str, pq.ParquetWriter] = {}
        self._meta_lock = threading.Lock()

    def start(
        self,
        session_tag: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self.enabled:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.session_tag = session_tag or dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.l2_written = 0
        self.trades_written = 0
        self.events_written = 0
        self.dropped = 0
        self._l2_writers.clear()
        self._tr_writers.clear()
        self._ev_writers.clear()
        if metadata is not None:
            self.save_metadata(metadata)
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
            self._thread.join(timeout=5.0)
        self._thread = None

    def save_metadata(self, metadata: Dict[str, Any]) -> Optional[Path]:
        if not self.session_tag:
            return None
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            path = self.out_dir / f"{self.session_tag}_meta.json"
            payload = dict(metadata)
            payload["session_tag"] = self.session_tag
            payload.setdefault("started_at", dt.datetime.now().isoformat(timespec="seconds"))
            tmp = self.out_dir / f".{self.session_tag}_meta.json.tmp"
            with self._meta_lock:
                tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
                tmp.replace(path)
            return path
        except Exception:
            return None

    def record_l2(self, snap: L2Snapshot) -> None:
        if not self.enabled:
            return
        rec = {
            "kind": "l2",
            "ts_ns": int(snap.ts_ns),
            "symbol": str(snap.symbol),
            "source": str(snap.source),
            "bbo_bid": float(snap.bbo_bid),
            "bbo_ask": float(snap.bbo_ask),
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
            "ts_ns": int(tick.ts_ns),
            "symbol": str(tick.symbol),
            "source": str(tick.source),
            "price": float(tick.price),
            "size": float(tick.size),
            "side": str(tick.side),
            "unreported": bool(tick.unreported),
        }
        try:
            self._q.put_nowait(rec)
        except queue.Full:
            self.dropped += 1

    def record_event(self, ev: DetectorEvent) -> None:
        if not self.enabled:
            return
        rec = {
            "kind": "event",
            "ts_ns": int(ev.ts_ns),
            "symbol": str(ev.symbol),
            "event_type": str(ev.event_type),
            "price": float(ev.price),
            "score": int(ev.score),
            "bias": str(ev.bias),
            "level_context": str(ev.level_context or ""),
            "summary": str(ev.summary or ""),
            "metrics_json": json.dumps(ev.metrics or {}, default=str),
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
            "events_written": self.events_written,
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

    def _get_writer(
        self,
        writers: Dict[str, pq.ParquetWriter],
        path: Path,
        schema: pa.Schema,
    ) -> pq.ParquetWriter:
        key = str(path)
        w = writers.get(key)
        if w is None:
            w = pq.ParquetWriter(key, schema=schema, compression="snappy")
            writers[key] = w
        return w

    def _close_writers(self) -> None:
        for pool in (self._l2_writers, self._tr_writers, self._ev_writers):
            for w in list(pool.values()):
                try:
                    w.close()
                except Exception:
                    pass
            pool.clear()

    def _flush_batches(
        self,
        l2_buf: Dict[str, List[Dict[str, Any]]],
        tr_buf: Dict[str, List[Dict[str, Any]]],
        ev_buf: Dict[str, List[Dict[str, Any]]],
    ) -> None:
        for sym, rows in list(l2_buf.items()):
            if not rows:
                continue
            path = self.out_dir / f"{sym}_{self.session_tag}_l2.parquet"
            tbl = pa.Table.from_pylist(rows, schema=L2_SCHEMA)
            self._get_writer(self._l2_writers, path, L2_SCHEMA).write_table(tbl)
            self.l2_written += len(rows)
            rows.clear()

        for sym, rows in list(tr_buf.items()):
            if not rows:
                continue
            path = self.out_dir / f"{sym}_{self.session_tag}_trades.parquet"
            tbl = pa.Table.from_pylist(rows, schema=TRADE_SCHEMA)
            self._get_writer(self._tr_writers, path, TRADE_SCHEMA).write_table(tbl)
            self.trades_written += len(rows)
            rows.clear()

        for sym, rows in list(ev_buf.items()):
            if not rows:
                continue
            path = self.out_dir / f"{sym}_{self.session_tag}_events.parquet"
            tbl = pa.Table.from_pylist(rows, schema=EVENT_SCHEMA)
            self._get_writer(self._ev_writers, path, EVENT_SCHEMA).write_table(tbl)
            self.events_written += len(rows)
            rows.clear()

    def _writer_loop(self) -> None:
        l2_buf: Dict[str, List[Dict[str, Any]]] = {}
        tr_buf: Dict[str, List[Dict[str, Any]]] = {}
        ev_buf: Dict[str, List[Dict[str, Any]]] = {}
        pending = 0
        try:
            while True:
                try:
                    item = self._q.get(timeout=0.5)
                except queue.Empty:
                    if pending > 0:
                        self._flush_batches(l2_buf, tr_buf, ev_buf)
                        pending = 0
                    if self._stop.is_set():
                        break
                    continue

                if item is None:
                    if pending > 0:
                        self._flush_batches(l2_buf, tr_buf, ev_buf)
                        pending = 0
                    break

                kind = item.pop("kind")
                sym = item["symbol"]
                if kind == "l2":
                    l2_buf.setdefault(sym, []).append(item)
                elif kind == "trade":
                    tr_buf.setdefault(sym, []).append(item)
                else:
                    ev_buf.setdefault(sym, []).append(item)
                pending += 1

                if pending >= self.flush_every:
                    self._flush_batches(l2_buf, tr_buf, ev_buf)
                    pending = 0
        finally:
            if pending > 0:
                try:
                    self._flush_batches(l2_buf, tr_buf, ev_buf)
                except Exception:
                    pass
            self._close_writers()
