/* 60 FPS Canvas2D Authentic Bookmap Liquidity Heatmap:
 *   - Persistent horizontal liquidity bands & glowing resting walls
 *   - Live Current Order Book (COB) horizontal depth strip flush against the DOM
 *   - True stepped horizontal-then-vertical BBO staircase + spread corridor fill
 *   - Coalesced 2-tone buy/sell split-pie volume dots with centered volume counts
 *   - Anti-overlap left-margin structural level pills
 *   - Decluttered translucent diamond microstructure markers ('key' | 'all' | 'off')
 *   - Interactive crosshair HUD showing Price, tick delta from BBO & historical size
 *   - Direct vertical drag-to-modify working order handles
 */

import { describeEvent } from './signal_meta.js?v=6';

const NICE_Y_STRIDES = [1, 2, 4, 5, 8, 10, 20, 25, 40, 50, 100, 200, 250, 400, 500, 1000, 2000];
const MIN_DOM_ROW_PX = 16;

function makeCssPalette(stops) {
  const pal = new Array(256);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let k = 0; k < stops.length - 1; k++) {
      if (t >= stops[k][0] && t <= stops[k + 1][0]) {
        s0 = stops[k];
        s1 = stops[k + 1];
        break;
      }
    }
    const span = Math.max(1e-6, s1[0] - s0[0]);
    const f = Math.max(0, Math.min(1, (t - s0[0]) / span));
    const r = Math.round(s0[1] + (s1[1] - s0[1]) * f);
    const g = Math.round(s0[2] + (s1[2] - s0[2]) * f);
    const b = Math.round(s0[3] + (s1[3] - s0[3]) * f);
    pal[i] = `rgb(${r},${g},${b})`;
  }
  return pal;
}

const PALETTE_CSS = {
  classic: makeCssPalette([
    [0.00, 6, 9, 18],
    [0.14, 14, 28, 56],
    [0.38, 28, 62, 114],
    [0.62, 62, 110, 152],
    [0.77, 198, 92, 24],
    [0.88, 245, 166, 35],
    [0.95, 255, 224, 88],
    [1.00, 255, 252, 232],
  ]),
  grayscale: makeCssPalette([
    [0.00, 8, 10, 14],
    [0.30, 26, 32, 42],
    [0.58, 68, 78, 92],
    [0.80, 148, 158, 170],
    [0.94, 220, 226, 234],
    [1.00, 255, 255, 255],
  ]),
  inferno: makeCssPalette([
    [0.00, 7, 10, 18],
    [0.25, 21, 30, 68],
    [0.50, 43, 86, 152],
    [0.70, 15, 168, 178],
    [0.84, 244, 198, 52],
    [0.94, 246, 118, 36],
    [1.00, 255, 252, 232],
  ]),
  iceberg: makeCssPalette([
    [0.00, 6, 12, 20],
    [0.30, 12, 40, 68],
    [0.58, 18, 102, 142],
    [0.80, 56, 206, 222],
    [0.93, 180, 248, 255],
    [1.00, 255, 255, 255],
  ]),
  viridis: makeCssPalette([
    [0.00, 8, 10, 20],
    [0.28, 52, 28, 86],
    [0.52, 38, 98, 132],
    [0.74, 48, 172, 118],
    [0.90, 186, 220, 52],
    [1.00, 253, 231, 37],
  ]),
};

export class PriceViewport {
  constructor() {
    this.anchorPrice = 21450.0;
    this.minTick = 0.25;
    this.decimals = 2;
    this.groupTicks = 1;
    this.rowHeight = 18;
    this.height = 500;
    this.autoCenter = true;
    this.onZoomChange = null;
  }

  get stepPrice() {
    return this.minTick * this.groupTicks;
  }

  get domRowStride() {
    if (this.rowHeight >= MIN_DOM_ROW_PX) return 1;
    const needed = MIN_DOM_ROW_PX / Math.max(0.01, this.rowHeight);
    for (let i = 0; i < NICE_Y_STRIDES.length; i++) {
      if (NICE_Y_STRIDES[i] >= needed) return NICE_Y_STRIDES[i];
    }
    return Math.ceil(needed / 100) * 100;
  }

  get domStepPrice() {
    return Number((this.stepPrice * this.domRowStride).toFixed(this.decimals + 4));
  }

  get domRowHeight() {
    return this.rowHeight * this.domRowStride;
  }

  bucketPrice(price) {
    const ds = this.domStepPrice;
    if (!(ds > 0)) return Number(Number(price).toFixed(this.decimals));
    const q = Math.round(price / ds) * ds;
    return Number(q.toFixed(this.decimals));
  }

  yToDomPrice(y) {
    const centerY = this.height * 0.5;
    const rowsFromAnchor = (centerY - y) / this.rowHeight;
    const raw = this.anchorPrice + rowsFromAnchor * this.stepPrice;
    return this.bucketPrice(raw);
  }

  priceToY(price) {
    const centerY = this.height * 0.5;
    const rowsFromAnchor = (price - this.anchorPrice) / this.stepPrice;
    return centerY - rowsFromAnchor * this.rowHeight;
  }

  yToPrice(y) {
    const centerY = this.height * 0.5;
    const rowsFromAnchor = (centerY - y) / this.rowHeight;
    const raw = this.anchorPrice + rowsFromAnchor * this.stepPrice;
    const q = Math.round(raw / this.stepPrice) * this.stepPrice;
    return Number(q.toFixed(this.decimals));
  }

  snapPrice(price) {
    const q = Math.round(price / this.stepPrice) * this.stepPrice;
    return Number(q.toFixed(this.decimals));
  }

  zoomY(factor) {
    this.rowHeight = Math.max(0.08, Math.min(36, this.rowHeight * factor));
    if (this.onZoomChange) this.onZoomChange();
  }

  resetZoom() {
    this.rowHeight = 18;
    if (this.onZoomChange) this.onZoomChange();
  }
}

export class HeatmapCanvas {
  constructor(canvas, viewport, callbacks) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', { alpha: false });
    this.vp = viewport;
    this.cb = callbacks || {};
    this.onDirty = this.cb.onDirty || null;

    this.columns = [];
    this.maxColumns = 1200;
    // Coalesced bubbles: { seq, tick, price, buyVol, sellVol, totalVol }
    this.bubbles = [];
    this.bubbleIndex = new Map();
    this.maxBubbles = 1500;

    this.liveBids = [];
    this.liveAsks = [];
    this.events = [];
    this.levels = {};
    this.zones = [];
    this.zoneReactions = [];
    this.pickingZone = false;
    this.orders = [];
    this.preview = null; // 2-step preview bracket object
    this.pickingSl = false; // one-click "Set SL on Chart" mode
    this.dragPreviewField = null; // 'entry_price' | 'stop_price' | 'tp1_price' | 'tp2_price'
    this.position = null;
    this.execMultiplier = 1.0;

    this.colWidth = 3.2;
    this.xOffsetCols = 0; // 0 = live right edge, > 0 = scrolled back in history
    this.cobWidth = 76;
    this.minBubbleSize = 5;
    this.blockThreshold = 50;
    this.showLevels = true;
    this.showBubbles = true;
    this.signalMode = 'edge'; // 'edge' | 'key' (score >= 80) | 'all' | 'off'
    this.width = 900;
    this.height = 500;
    this.dpr = window.devicePixelRatio || 1;

    this.dragOrder = null;
    this.dragPreviewPrice = null;
    this.hoverEvents = [];
    this.crosshair = null; // { x, y, price, histSize }
    this.isPanning = false;
    this.panStartX = 0;
    this.panStartY = 0;
    this.panStartXOffset = 0;
    this.panStartAnchor = 0;
    this.colCounter = 0;

    this._bindEvents();
    this.resize();
  }

  _markDirty(immediate = false) {
    if (this.onDirty) this.onDirty(immediate);
  }

  resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = Math.max(200, Math.floor(rect.width));
    this.height = Math.max(200, Math.floor(rect.height));
    this.canvas.width = Math.floor(this.width * this.dpr);
    this.canvas.height = Math.floor(this.height * this.dpr);
    this.canvas.style.width = `${this.width}px`;
    this.canvas.style.height = `${this.height}px`;
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.vp.height = this.height;
    this._markDirty(true);
  }

  resetData() {
    this.columns = [];
    this.bubbles = [];
    this.bubbleIndex.clear();
    this.liveBids = [];
    this.liveAsks = [];
    this.colCounter = 0;
    this._markDirty(true);
  }

  setLiveBook(bids, asks) {
    this.liveBids = bids || [];
    this.liveAsks = asks || [];
    this._markDirty();
  }

  pushColumns(cols) {
    for (const c of cols) {
      c._seq = this.colCounter++;
      this.columns.push(c);
    }
    if (this.columns.length > this.maxColumns) {
      this.columns.splice(0, this.columns.length - this.maxColumns);
    }
    this._markDirty();
  }

  pushTrades(trBatch, alignByTs = false) {
    const curSeq = Math.max(0, this.colCounter - 1);
    const step = this.vp.stepPrice;
    const cols = this.columns;
    const hasColTs = alignByTs && cols.length > 0 && cols[0].ts_ns != null;

    const findSeqForTs = (tsNs) => {
      if (!hasColTs) return curSeq;
      let lo = 0;
      let hi = cols.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if ((cols[mid].ts_ns || 0) < tsNs) lo = mid + 1;
        else hi = mid;
      }
      return cols[lo]._seq;
    };

    for (const t of trBatch) {
      if (t.unreported || t.size <= 0) continue;
      const tradeSeq = (alignByTs && t.ts_ns) ? findSeqForTs(Number(t.ts_ns)) : curSeq;
      const bucketSeq = Math.floor(tradeSeq / 2) * 2;
      const tk = Math.round(t.price / step);
      const key = `${bucketSeq}:${tk}`;
      let b = this.bubbleIndex.get(key);
      if (!b) {
        b = {
          seq: tradeSeq,
          tk,
          price: Number((tk * step).toFixed(this.vp.decimals)),
          buyVol: 0,
          sellVol: 0,
          totalVol: 0,
        };
        this.bubbleIndex.set(key, b);
        this.bubbles.push(b);
      }
      if (t.side === 'buy') b.buyVol += t.size;
      else if (t.side === 'sell') b.sellVol += t.size;
      else {
        b.buyVol += t.size * 0.5;
        b.sellVol += t.size * 0.5;
      }
      b.totalVol += t.size;
    }
    if (this.bubbles.length > this.maxBubbles) {
      const removed = this.bubbles.splice(0, this.bubbles.length - this.maxBubbles);
      for (const r of removed) {
        this.bubbleIndex.delete(`${Math.floor(r.seq / 2) * 2}:${r.tk}`);
      }
    }
    if (trBatch && trBatch.length) this._markDirty();
  }

  _visibleEvents() {
    if (this.signalMode === 'off') return [];
    let list;
    if (this.signalMode === 'edge') {
      const edgeTypes = new Set(['CLIMAX_REVERSAL', 'DELTA_EXTREME', 'ABSORPTION', 'IMBALANCE']);
      list = this.events.filter((e) => edgeTypes.has(e.event_type));
    } else if (this.signalMode === 'key') {
      list = this.events.filter((e) => (e.score || 0) >= 80);
    } else {
      list = this.events;
    }
    return list.slice(-60);
  }

  zoomX(factor) {
    this.colWidth = Math.max(0.6, Math.min(14.0, this.colWidth * factor));
    this._markDirty(true);
  }

  zoomY(factor) {
    this.vp.zoomY(factor);
    this._markDirty(true);
  }

  panX(deltaCols) {
    const maxOff = Math.max(0, this.columns.length - 15);
    this.xOffsetCols = Math.max(0, Math.min(maxOff, this.xOffsetCols + deltaCols));
    if (this.cb.onPanOffsetChange) this.cb.onPanOffsetChange(this.xOffsetCols);
    this._markDirty(true);
  }

  jumpToLive() {
    this.xOffsetCols = 0;
    if (this.cb.onPanOffsetChange) this.cb.onPanOffsetChange(0);
    this._markDirty(true);
  }

  resetView() {
    this.colWidth = 3.2;
    this.xOffsetCols = 0;
    this.vp.resetZoom();
    this.vp.autoCenter = true;
    if (this.cb.onAutoCenterChange) this.cb.onAutoCenterChange(true);
    if (this.cb.onPanOffsetChange) this.cb.onPanOffsetChange(0);
    this._markDirty(true);
  }

  _refSeq() {
    if (!this.columns.length) return 0;
    return this.columns[this.columns.length - 1]._seq - this.xOffsetCols;
  }

  _lookupHistSize(x, price) {
    if (!this.columns.length) return null;
    const drawRightX = this.width - this.cobWidth;
    if (x < 0 || x > drawRightX) return null;
    const refSeq = this._refSeq();
    const targetSeq = Math.round(refSeq - (drawRightX - x) / this.colWidth);
    let col = null;
    for (let i = this.columns.length - 1; i >= 0; i--) {
      if (this.columns[i]._seq <= targetSeq) {
        col = this.columns[i];
        break;
      }
    }
    if (!col) return null;
    const tol = this.vp.stepPrice * 0.55;
    if (col.prices && col.sizes) {
      const pr = col.prices;
      const sz = col.sizes;
      for (let i = 0; i < pr.length; i++) {
        if (Math.abs(pr[i] - price) <= tol) {
          return sz[i];
        }
      }
      return 0;
    }
    if (!col.pixels) return null;
    for (let i = 0; i < col.pixels.length; i++) {
      const px = col.pixels[i];
      if (Math.abs(px[0] - price) <= tol) {
        return px[5] !== undefined ? px[5] : null;
      }
    }
    return 0;
  }

  _formatOrderTypeBadge(otype, action) {
    const ot = String(otype || 'LMT').toUpperCase();
    if (ot === 'MKT') return action === 'BUY' ? 'MKT (Lift)' : 'MKT (Hit)';
    return ot;
  }

  _fmtSignedUsd(val) {
    const n = Number(val || 0);
    return `${n >= 0 ? '+' : '-'}$${Math.abs(n).toFixed(2)}`;
  }

  _calcOrderPnl(orders, opx) {
    if (!orders || !orders.length || !(opx > 0)) return null;
    const first = orders[0];
    const role = String(first.role || '').toUpperCase();
    const pos = this.position;
    const hasPos = Boolean(pos && pos.qty !== 0 && pos.avg_cost > 0);
    const isExit = role.startsWith('SL') || role.startsWith('TP')
      || (hasPos && ((pos.qty > 0 && first.action === 'SELL') || (pos.qty < 0 && first.action === 'BUY')));
    if (!isExit) return null;

    let ref = 0;
    let dir = 0;
    if (hasPos) {
      ref = Number(pos.avg_cost);
      dir = pos.qty > 0 ? 1 : -1;
    } else {
      const parentId = first.parent_id;
      const entry = (parentId && this.orders.find((x) => x.order_id === parentId))
        || this.orders.find((x) => String(x.role || '').toUpperCase() === 'ENTRY');
      if (!entry) return null;
      ref = Number(entry.limit_price || entry.stop_price || 0);
      dir = entry.action === 'BUY' ? 1 : -1;
    }
    if (!(ref > 0) || !dir) return null;
    const qty = orders.reduce((s, o) => s + Number(o.qty || 0), 0);
    const mult = Number(this.execMultiplier || 1.0);
    const pnl = (opx - ref) * dir * qty * mult;
    return { pnl, text: this._fmtSignedUsd(pnl) };
  }

  _groupedOrders() {
    const groups = new Map();
    const step = this.vp.stepPrice;
    for (const o of this.orders) {
      const opx = o.order_type === 'STP' ? o.stop_price : (o.limit_price || o.stop_price);
      if (!opx) continue;
      const tk = Math.round(opx / step);
      let g = groups.get(tk);
      if (!g) {
        g = { tk, price: opx, orders: [] };
        groups.set(tk, g);
      }
      g.orders.push(o);
    }
    return [...groups.values()];
  }

  _previewHandles() {
    const p = this.preview;
    if (!p) return [];
    const list = [];
    const isMkt = p.order_type === 'MKT';
    const entryPx = isMkt ? (p.ref_price || p.entry_price || this.vp.anchorPrice) : (p.entry_price ?? p.ref_price ?? this.vp.anchorPrice);
    if (entryPx != null) {
      const badge = this._formatOrderTypeBadge(p.order_type, p.action);
      list.push({
        field: 'entry_price',
        label: `PRE ${p.action} ${p.qty} ${badge}`,
        price: entryPx,
        color: p.action === 'BUY' ? '#38bdf8' : '#fb923c',
        draggable: !isMkt,
        approx: isMkt,
      });
    }
    if (p.attach_bracket && p.stop_price != null) {
      list.push({ field: 'stop_price', label: `PRE SL STP`, price: p.stop_price, color: '#ef4444', draggable: true });
    }
    if (p.attach_bracket && p.tp1_price != null) {
      list.push({ field: 'tp1_price', label: p.split ? 'PRE TP1 LMT' : 'PRE TP LMT', price: p.tp1_price, color: '#22c55e', draggable: true });
    }
    if (p.attach_bracket && p.split && p.tp2_price != null) {
      list.push({ field: 'tp2_price', label: 'PRE TP2 LMT', price: p.tp2_price, color: '#10b981', draggable: true });
    }
    return list;
  }

  _bindEvents() {
    this.canvas.addEventListener('pointerdown', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const y = e.clientY - rect.top;
      const x = e.clientX - rect.left;

      // Click-to-add custom zone price picker
      if (this.pickingZone) {
        const px = this.vp.yToPrice(y);
        this.pickingZone = false;
        if (this.cb.onZonePicked) this.cb.onZonePicked(px);
        return;
      }

      // One-click "Set SL on Chart" mode OR Alt+Click snaps Stop-Loss straight to clicked price
      if (this.preview && this.preview.attach_bracket && (this.pickingSl || e.altKey)) {
        const px = this.vp.yToPrice(y);
        const refEntry = this.preview.entry_price != null
          ? this.preview.entry_price
          : (this.preview.ref_price || this.vp.anchorPrice);
        const isBuy = this.preview.action === 'BUY';
        if ((isBuy && px >= refEntry) || (!isBuy && px <= refEntry)) {
          if (this.cb.onInvalidSlPick) this.cb.onInvalidSlPick(this.preview.action, refEntry);
          return;
        }
        this.preview.stop_price = px;
        this.pickingSl = false;
        if (this.cb.onPickSlEnd) this.cb.onPickSlEnd();
        if (this.cb.onPreviewChange) this.cb.onPreviewChange(this.preview, 'stop_price');
        return;
      }

      // Check 2-step preview handles & working order lines strictly on the chart plot (not COB/price margin)
      const plotW = Math.max(120, this.width - this.cobWidth);
      if (x <= plotW) {
        for (const h of this._previewHandles()) {
          if (h.draggable === false) continue;
          if (Math.abs(y - this.vp.priceToY(h.price)) <= 9) {
            this.dragPreviewField = h.field;
            this.canvas.setPointerCapture(e.pointerId);
            return;
          }
        }

        for (const g of this._groupedOrders()) {
          if (Math.abs(y - this.vp.priceToY(g.price)) <= 8) {
            this.dragOrder = g;
            this.dragPreviewPrice = g.price;
            this.canvas.setPointerCapture(e.pointerId);
            return;
          }
        }
      }

      if (this.signalMode !== 'off') {
        const hits = this._hitTestEvents(x, y);
        if (hits.length && this.cb.onEventClick) {
          this.cb.onEventClick(hits[0]);
          return;
        }
      }

      this.isPanning = true;
      this.panStartX = x;
      this.panStartY = y;
      this.panStartXOffset = this.xOffsetCols;
      this.panStartAnchor = this.vp.anchorPrice;
      this.vp.autoCenter = false;
      if (this.cb.onAutoCenterChange) this.cb.onAutoCenterChange(false);
      this.canvas.setPointerCapture(e.pointerId);
      this._markDirty(true);
    });

    this.canvas.addEventListener('pointermove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const price = this.vp.yToPrice(y);
      this.crosshair = { x, y, price, histSize: this._lookupHistSize(x, price) };
      this._markDirty(true);

      if (this.dragPreviewField && this.preview) {
        let clamped = price;
        if (this.dragPreviewField === 'stop_price') {
          const refEntry = this.preview.entry_price != null
            ? this.preview.entry_price
            : (this.preview.ref_price || this.vp.anchorPrice);
          const step = this.vp.minTick || this.vp.stepPrice;
          clamped = this.preview.action === 'BUY'
            ? Math.min(price, Number((refEntry - step).toFixed(this.vp.decimals)))
            : Math.max(price, Number((refEntry + step).toFixed(this.vp.decimals)));
        }
        this.preview[this.dragPreviewField] = clamped;
        if (this.cb.onPreviewChange) this.cb.onPreviewChange(this.preview, this.dragPreviewField);
        this.canvas.style.cursor = 'ns-resize';
        return;
      }

      if (this.dragOrder) {
        this.dragPreviewPrice = price;
        this.canvas.style.cursor = 'ns-resize';
        return;
      }
      if (this.isPanning) {
        const dx = x - this.panStartX;
        const dy = y - this.panStartY;
        const dRows = dy / this.vp.rowHeight;
        this.vp.anchorPrice = this.vp.snapPrice(this.panStartAnchor + dRows * this.vp.stepPrice);
        const maxOff = Math.max(0, this.columns.length - 15);
        this.xOffsetCols = Math.max(0, Math.min(maxOff, this.panStartXOffset + dx / Math.max(0.6, this.colWidth)));
        if (this.cb.onPanOffsetChange) this.cb.onPanOffsetChange(this.xOffsetCols);
        return;
      }

      let cursor = 'crosshair';
      const plotW = Math.max(120, this.width - this.cobWidth);
      if (x <= plotW) {
        for (const h of this._previewHandles()) {
          if (Math.abs(y - this.vp.priceToY(h.price)) <= 9) {
            cursor = 'ns-resize';
            break;
          }
        }
        if (cursor === 'crosshair') {
          for (const g of this._groupedOrders()) {
            if (Math.abs(y - this.vp.priceToY(g.price)) <= 8) {
              cursor = 'ns-resize';
              break;
            }
          }
        }
      }
      this.hoverEvents = this.signalMode !== 'off' ? this._hitTestEvents(x, y) : [];
      if (this.hoverEvents.length) cursor = 'pointer';
      this.canvas.style.cursor = cursor;
    });

    this.canvas.addEventListener('pointerleave', () => {
      this.crosshair = null;
      this.hoverEvents = [];
      this._markDirty(true);
    });

    const endDrag = () => {
      if (this.dragPreviewField) {
        this.dragPreviewField = null;
        this.canvas.style.cursor = 'crosshair';
        this._markDirty(true);
        return;
      }
      if (this.dragOrder && this.dragPreviewPrice != null) {
        const list = this.dragOrder.orders || [this.dragOrder];
        const orig = this.dragOrder.price;
        if (Math.abs(this.dragPreviewPrice - (orig || 0)) >= this.vp.minTick * 0.5) {
          if (this.cb.onOrdersModifyBatch) {
            this.cb.onOrdersModifyBatch(list, this.dragPreviewPrice);
          } else if (this.cb.onOrderModify) {
            for (const ord of list) {
              this.cb.onOrderModify(ord, this.dragPreviewPrice);
            }
          }
        }
      }
      this.dragOrder = null;
      this.dragPreviewPrice = null;
      this.isPanning = false;
      this.canvas.style.cursor = 'crosshair';
      this._markDirty(true);
    };

    this.canvas.addEventListener('pointerup', endDrag);
    this.canvas.addEventListener('pointercancel', endDrag);

    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      if (e.shiftKey) {
        // Shift + Scroll = Y-axis zoom (rowHeight synced with DOM ladder)
        this.zoomY(e.deltaY < 0 ? 1.16 : 0.86);
      } else if (e.ctrlKey || e.metaKey) {
        // Ctrl/Cmd + Scroll = X-axis zoom (colWidth)
        this.zoomX(e.deltaY < 0 ? 1.15 : 0.87);
      } else if (e.altKey) {
        // Alt + Scroll = horizontal history pan
        this.panX(Math.sign(e.deltaY) * 18);
      } else {
        this.vp.autoCenter = false;
        if (this.cb.onAutoCenterChange) this.cb.onAutoCenterChange(false);
        this.vp.anchorPrice = this.vp.snapPrice(
          this.vp.anchorPrice - Math.sign(e.deltaY) * this.vp.domStepPrice * 2
        );
        this._markDirty(true);
      }
    }, { passive: false });
  }

  _hitTestEvents(x, y) {
    if (!this.columns.length) return [];
    const latestSeq = this._refSeq();
    const drawRightX = this.width - this.cobWidth;
    const vis = this._visibleEvents();
    const hits = [];
    for (let i = vis.length - 1; i >= 0; i--) {
      const ev = vis[i];
      const seq = ev._seq ?? latestSeq;
      const ex = drawRightX - (latestSeq - seq) * this.colWidth;
      const ey = this.vp.priceToY(ev.price);
      if (Math.abs(x - ex) <= 14 && Math.abs(y - ey) <= 14) {
        hits.push(ev);
        if (hits.length >= 4) break;
      }
    }
    return hits;
  }

  render() {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const drawRightX = w - this.cobWidth;

    ctx.fillStyle = '#060912';
    ctx.fillRect(0, 0, w, h);

    // Subtle horizontal grid aligned 1:1 with adaptive DOM rows (never crunches when zoomed out)
    const rowH = this.vp.rowHeight;
    const gridStep = this.vp.domStepPrice;
    const topPx = this.vp.yToPrice(0);
    const botPx = this.vp.yToPrice(h);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.06)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    if (gridStep > 0) {
      const minIdx = Math.floor(botPx / gridStep) - 1;
      const maxIdx = Math.ceil(topPx / gridStep) + 1;
      const maxLines = Math.ceil(h / Math.max(12, this.vp.domRowHeight)) + 6;
      const safeMaxIdx = Math.min(maxIdx, minIdx + maxLines);
      for (let idx = minIdx; idx <= safeMaxIdx; idx++) {
        const y = Math.round(this.vp.priceToY(idx * gridStep)) + 0.5;
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
      }
    }
    ctx.stroke();

    if (!this.columns.length) return;
    const latestSeq = this._refSeq();
    const halfBand = Math.max(0.8, rowH * 0.49);

    // 1. Scrolling Liquidity Heatmap columns (typed arrays + precomputed CSS palette)
    for (let c = this.columns.length - 1; c >= 0; c--) {
      const col = this.columns[c];
      const x = drawRightX - (latestSeq - col._seq) * this.colWidth;
      if (x + this.colWidth < 0) break;
      if (x > drawRightX + 1) continue;
      const colW = Math.ceil(this.colWidth + 0.6);
      const fx = Math.floor(x);
      const bh = Math.ceil(halfBand * 2);
      if (col.prices && col.lutIdx) {
        const pr = col.prices;
        const li = col.lutIdx;
        const pal = PALETTE_CSS[col.scheme] || PALETTE_CSS.classic;
        for (let i = 0; i < pr.length; i++) {
          const idx = li[i];
          if (idx < 8) continue;
          const y = this.vp.priceToY(pr[i]);
          if (y < -rowH || y > h + rowH) continue;
          ctx.fillStyle = pal[idx];
          ctx.fillRect(fx, Math.floor(y - halfBand), colW, bh);
        }
      } else if (col.pixels) {
        const pxArr = col.pixels;
        for (let i = 0; i < pxArr.length; i++) {
          const [price, r, g, b, intensity] = pxArr[i];
          if (intensity < 0.03) continue;
          const y = this.vp.priceToY(price);
          if (y < -rowH || y > h + rowH) continue;
          ctx.fillStyle = `rgb(${r},${g},${b})`;
          ctx.fillRect(fx, Math.floor(y - halfBand), colW, bh);
        }
      }
    }

    // 1b. Active Price Zones (Custom, Daily/1H MAs, Drendel Gaps) shaded bands
    if (this.zones && this.zones.length) {
      const reactById = new Map((this.zoneReactions || []).map((r) => [r.id, r]));
      ctx.save();
      ctx.font = '700 9px ui-monospace, SFMono-Regular, monospace';
      for (const z of this.zones) {
        if (!z.enabled) continue;
        const yTop = this.vp.priceToY(Number(z.high));
        const yBot = this.vp.priceToY(Number(z.low));
        const ry = Math.min(yTop, yBot);
        const rh = Math.max(2, Math.abs(yBot - yTop));
        if (ry > h || ry + rh < 0) continue;
        const col = z.color || '#38bdf8';
        ctx.globalAlpha = z.kind === 'custom' ? 0.16 : 0.10;
        ctx.fillStyle = col;
        ctx.fillRect(0, ry, drawRightX, rh);
        ctx.globalAlpha = z.kind === 'custom' ? 0.65 : 0.42;
        ctx.strokeStyle = col;
        ctx.lineWidth = z.kind === 'custom' ? 1.2 : 0.9;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(0, ry);
        ctx.lineTo(drawRightX, ry);
        ctx.moveTo(0, ry + rh);
        ctx.lineTo(drawRightX, ry + rh);
        ctx.stroke();
        ctx.setLineDash([]);
        const react = reactById.get(z.id);
        const badge = react && react.status === 'INSIDE' ? ` · ${react.verdict}` : '';
        const txt = `${z.label}${badge}`;
        const tw = ctx.measureText(txt).width + 8;
        const lx = Math.max(8, drawRightX - tw - 8);
        const ly = Math.max(12, Math.min(h - 14, ry + Math.min(rh * 0.5, 10)));
        ctx.globalAlpha = 0.9;
        ctx.fillStyle = 'rgba(6, 9, 18, 0.86)';
        ctx.fillRect(lx, ly - 6.5, tw, 12.5);
        ctx.fillStyle = col;
        ctx.fillText(txt, lx + 4, ly + 2.5);
      }

      // Off-screen nearest zone indicators so loaded zones are NEVER invisible
      let nearAbove = null;
      let nearBelow = null;
      for (const z of this.zones) {
        if (!z.enabled) continue;
        const zLow = Number(z.low);
        const zHigh = Number(z.high);
        const zMid = 0.5 * (zLow + zHigh);
        if (zLow > topPx) {
          const dist = zLow - topPx;
          if (!nearAbove || dist < nearAbove.dist) nearAbove = { z, mid: zMid, dist: zMid - this.vp.anchorPrice };
        } else if (zHigh < botPx) {
          const dist = botPx - zHigh;
          if (!nearBelow || dist < nearBelow.dist) nearBelow = { z, mid: zMid, dist: this.vp.anchorPrice - zMid };
        }
      }
      const drawEdgePill = (item, isTop) => {
        const arrow = isTop ? '↑' : '↓';
        const sign = isTop ? '+' : '−';
        const txt = `${arrow} ${item.z.label} @ ${item.mid.toFixed(this.vp.decimals)} (${sign}${Math.abs(item.dist).toFixed(this.vp.decimals)})`;
        const tw = ctx.measureText(txt).width + 10;
        const lx = Math.max(8, drawRightX - tw - 8);
        const ly = isTop ? 12 : h - 14;
        ctx.globalAlpha = 0.9;
        ctx.fillStyle = 'rgba(6, 9, 18, 0.90)';
        ctx.fillRect(lx, ly - 6.5, tw, 13);
        ctx.strokeStyle = item.z.color || '#38bdf8';
        ctx.lineWidth = 1;
        ctx.strokeRect(lx, ly - 6.5, tw, 13);
        ctx.fillStyle = item.z.color || '#38bdf8';
        ctx.fillText(txt, lx + 5, ly + 2.5);
      };
      if (nearAbove) drawEdgePill(nearAbove, true);
      if (nearBelow) drawEdgePill(nearBelow, false);
      ctx.restore();
    }

    // 2. Structural levels (lines + anti-overlap pills along LEFT margin)
    if (this.showLevels) {
      const levelColors = {
        VWAP: '#facc15',
        'VWAP+1': 'rgba(250,204,21,0.45)',
        'VWAP-1': 'rgba(250,204,21,0.45)',
        POC: '#f97316',
        VAH: '#38bdf8',
        VAL: '#38bdf8',
        HOD: '#4ade80',
        LOD: '#f87171',
        PDH: '#c084fc',
        PDL: '#c084fc',
        PMH: '#34d399',
        PML: '#fb7185',
        WHOLE: 'rgba(148,163,184,0.55)',
        HALF: 'rgba(148,163,184,0.35)',
        EP_D1H: '#22d3ee',
        EP_D1L: '#fb7185',
      };
      const items = Object.entries(this.levels || {})
        .filter(([name, lpx]) => lpx && levelColors[name])
        .map(([name, lpx]) => ({ name, lpx, y: this.vp.priceToY(lpx) }))
        .filter((d) => d.y >= -10 && d.y <= h + 10)
        .sort((a, b) => a.y - b.y);

      for (const d of items) {
        ctx.save();
        ctx.strokeStyle = levelColors[d.name];
        ctx.globalAlpha = d.name.startsWith('VWAP') && d.name !== 'VWAP' ? 0.5 : 0.72;
        ctx.lineWidth = d.name === 'VWAP' || d.name === 'POC' || d.name.startsWith('EP_') ? 1.4 : 1;
        ctx.setLineDash(d.name === 'VWAP' || d.name === 'POC' ? [] : [5, 4]);
        ctx.beginPath();
        ctx.moveTo(0, d.y);
        ctx.lineTo(drawRightX, d.y);
        ctx.stroke();
        ctx.restore();
      }

      // Collision-free left-margin pills with connector tick when shifted
      ctx.font = '700 9.5px ui-monospace, SFMono-Regular, monospace';
      let lastPillY = -999;
      for (const d of items) {
        let py = Math.max(32, d.y);
        if (py - lastPillY < 15) py = lastPillY + 15;
        if (py > h - 10) continue;
        lastPillY = py;
        const txt = `${d.name} ${Number(d.lpx).toFixed(this.vp.decimals)}`;
        const tw = ctx.measureText(txt).width + 10;
        if (Math.abs(py - d.y) >= 3) {
          ctx.strokeStyle = levelColors[d.name];
          ctx.lineWidth = 0.8;
          ctx.beginPath();
          ctx.moveTo(2, d.y);
          ctx.lineTo(6, py);
          ctx.stroke();
        }
        ctx.fillStyle = 'rgba(6, 9, 18, 0.86)';
        ctx.fillRect(6, py - 7, tw, 13.5);
        ctx.fillStyle = levelColors[d.name];
        ctx.fillRect(6, py - 7, 2.5, 13.5);
        ctx.fillText(txt, 12, py + 3);
      }
    }

    // 3. Subtle Spread Corridor Fill + True Stepped BBO Staircase Lines
    let prevBidY = null;
    let prevAskY = null;
    let prevX = null;
    ctx.fillStyle = 'rgba(148, 163, 184, 0.08)';
    for (let c = 0; c < this.columns.length; c++) {
      const col = this.columns[c];
      if (!col.bbo_bid || !col.bbo_ask) continue;
      const x = drawRightX - (latestSeq - col._seq) * this.colWidth;
      if (x < -this.colWidth) continue;
      const by = this.vp.priceToY(col.bbo_bid);
      const ay = this.vp.priceToY(col.bbo_ask);
      if (prevX !== null) {
        const yTop = Math.min(prevAskY, prevBidY);
        const yBot = Math.max(prevAskY, prevBidY);
        ctx.fillRect(prevX, yTop, Math.max(1, x - prevX), Math.max(1, yBot - yTop));
      }
      prevX = x;
      prevBidY = by;
      prevAskY = ay;
    }

    const drawStaircase = (field, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      let started = false;
      let lastY = 0;
      for (let c = 0; c < this.columns.length; c++) {
        const col = this.columns[c];
        const val = col[field];
        if (!val) continue;
        const x = drawRightX - (latestSeq - col._seq) * this.colWidth;
        if (x < -this.colWidth) continue;
        const y = this.vp.priceToY(val);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, lastY); // Horizontal hold
          ctx.lineTo(x, y);     // Crisp vertical step
        }
        lastY = y;
      }
      if (started) ctx.lineTo(drawRightX, lastY);
      ctx.stroke();
    };
    drawStaircase('bbo_bid', '#22c55e');
    drawStaircase('bbo_ask', '#f43f5e');

    // 4. Coalesced 2-Tone Split-Pie Volume Dots with Centered Volume Text
    if (this.showBubbles) {
      const scale = this.vp.minTick < 0.05 ? 0.34 : 1.45;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (let i = 0; i < this.bubbles.length; i++) {
        const b = this.bubbles[i];
        if (b.totalVol < this.minBubbleSize) continue;
        const x = drawRightX - (latestSeq - b.seq) * this.colWidth;
        if (x < -26 || x > drawRightX - 2) continue;
        const y = this.vp.priceToY(b.price);
        if (y < -26 || y > h + 26) continue;

        const rad = Math.max(3.5, Math.min(22, Math.sqrt(b.totalVol) * scale));
        const buyFrac = b.totalVol > 0 ? b.buyVol / b.totalVol : 0.5;
        const startAng = -Math.PI * 0.5;
        const splitAng = startAng + buyFrac * Math.PI * 2;

        // Buy green sector
        if (buyFrac > 0.005) {
          ctx.beginPath();
          if (buyFrac < 0.995) ctx.moveTo(x, y);
          ctx.arc(x, y, rad, startAng, splitAng);
          ctx.closePath();
          ctx.fillStyle = 'rgba(34, 197, 94, 0.80)';
          ctx.fill();
        }
        // Sell red sector
        if (buyFrac < 0.995) {
          ctx.beginPath();
          if (buyFrac > 0.005) ctx.moveTo(x, y);
          ctx.arc(x, y, rad, splitAng, startAng + Math.PI * 2);
          ctx.closePath();
          ctx.fillStyle = 'rgba(239, 68, 68, 0.82)';
          ctx.fill();
        }

        // Crisp dark outline (or gold halo ring for institutional block prints)
        ctx.beginPath();
        ctx.arc(x, y, rad, 0, Math.PI * 2);
        const isBlock = this.blockThreshold > 0 && b.totalVol >= this.blockThreshold;
        ctx.strokeStyle = isBlock ? '#facc15' : 'rgba(6, 9, 18, 0.88)';
        ctx.lineWidth = isBlock ? 2.1 : 1.2;
        ctx.stroke();

        if (rad >= 10) {
          ctx.fillStyle = '#ffffff';
          ctx.font = `700 ${rad >= 15 ? 10 : 8.5}px ui-monospace, SFMono-Regular, monospace`;
          ctx.fillText(Math.round(b.totalVol).toString(), x, y + 0.5);
        }
      }
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
    }

    // 5. Decluttered Microstructure Markers (diamond + directional pill + stack count)
    const visEvents = this._visibleEvents();
    if (visEvents.length) {
      const placedLabels = [];
      ctx.font = '700 8.5px ui-monospace, SFMono-Regular, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (let i = visEvents.length - 1; i >= 0; i--) {
        const ev = visEvents[i];
        const seq = ev._seq ?? latestSeq;
        const x = drawRightX - (latestSeq - seq) * this.colWidth;
        if (x < 0 || x > drawRightX - 4) continue;
        const y = this.vp.priceToY(ev.price);
        if (y < 0 || y > h) continue;
        const desc = describeEvent(ev);
        const color = desc.color;

        // Sleek translucent diamond directly at signal coordinate
        ctx.save();
        ctx.translate(x, y);
        ctx.rotate(Math.PI * 0.25);
        ctx.fillStyle = color;
        ctx.globalAlpha = 0.85;
        ctx.fillRect(-4, -4, 8, 8);
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 0.9;
        ctx.strokeRect(-4, -4, 8, 8);
        ctx.restore();

        // Count overlapping events at this same spot so stacked signals are never hidden silently
        let stackCount = 0;
        for (let j = 0; j < visEvents.length; j++) {
          if (j === i) continue;
          const other = visEvents[j];
          const oseq = other._seq ?? latestSeq;
          const ox = drawRightX - (latestSeq - oseq) * this.colWidth;
          const oy = this.vp.priceToY(other.price);
          if (Math.abs(ox - x) <= 14 && Math.abs(oy - y) <= 14) stackCount++;
        }

        // De-overlapped directional pill offset vertically away from BBO
        const collides = placedLabels.some((p) => Math.abs(p.x - x) < 44 && Math.abs(p.y - y) < 20);
        if (!collides) {
          const ly = ev.bias === 'bull' ? y + 16 : y - 16;
          const pillText = stackCount > 0 ? `${desc.badge} +${stackCount}` : desc.badge;
          const pw = Math.max(32, ctx.measureText(pillText).width + 8);
          placedLabels.push({ x, y });
          ctx.fillStyle = 'rgba(6, 9, 18, 0.88)';
          ctx.fillRect(x - pw * 0.5, ly - 6.5, pw, 13);
          ctx.strokeStyle = color;
          ctx.lineWidth = 0.9;
          ctx.strokeRect(x - pw * 0.5, ly - 6.5, pw, 13);
          ctx.fillStyle = color;
          ctx.fillText(pillText, x, ly + 0.5);
        }
      }
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
    }

    // 6. Live Current Order Book (COB) Horizontal Depth Strip (bucketed by domRowStride when zoomed out)
    ctx.fillStyle = '#090e1a';
    ctx.fillRect(drawRightX, 0, this.cobWidth, h);
    const cobBuckets = new Map(); // bucketPrice -> { bid, ask }
    for (const [p, s] of this.liveBids) {
      const bp = this.vp.domRowStride > 1 ? this.vp.bucketPrice(p) : p;
      const cur = cobBuckets.get(bp) || { bid: 0, ask: 0 };
      cur.bid += s;
      cobBuckets.set(bp, cur);
    }
    for (const [p, s] of this.liveAsks) {
      const bp = this.vp.domRowStride > 1 ? this.vp.bucketPrice(p) : p;
      const cur = cobBuckets.get(bp) || { bid: 0, ask: 0 };
      cur.ask += s;
      cobBuckets.set(bp, cur);
    }
    const cobRowH = this.vp.domRowHeight;
    const cobHalf = Math.max(1.5, Math.min(cobRowH * 0.46, 12));
    let maxCob = 1;
    for (const { bid, ask } of cobBuckets.values()) {
      if (bid > maxCob) maxCob = bid;
      if (ask > maxCob) maxCob = ask;
    }
    const barMaxW = this.cobWidth - 28;
    ctx.font = '600 9px ui-monospace, SFMono-Regular, monospace';
    ctx.textBaseline = 'middle';
    for (const [p, { bid, ask }] of cobBuckets.entries()) {
      const y = this.vp.priceToY(p);
      if (y < -cobRowH || y > h + cobRowH) continue;
      if (bid > 0 && ask > 0) {
        // Same bucket holds both bid & ask when zoomed out -> split upper Ask / lower Bid so labels never overlap
        const subH = Math.max(2, Math.floor(cobHalf) - 1);
        const aw = Math.max(2, (ask / maxCob) * barMaxW);
        ctx.fillStyle = 'rgba(244, 63, 94, 0.65)';
        ctx.fillRect(drawRightX + 1, Math.floor(y - subH), aw, subH);
        const bw = Math.max(2, (bid / maxCob) * barMaxW);
        ctx.fillStyle = 'rgba(20, 184, 166, 0.65)';
        ctx.fillRect(drawRightX + 1, Math.floor(y + 1), bw, subH);
        if (cobRowH >= 16) {
          ctx.font = '600 8px ui-monospace, SFMono-Regular, monospace';
          ctx.fillStyle = '#fecdd3';
          ctx.fillText(Math.round(ask).toString(), drawRightX + aw + 3, y - Math.max(4, subH * 0.5));
          ctx.fillStyle = '#99f6e4';
          ctx.fillText(Math.round(bid).toString(), drawRightX + bw + 3, y + Math.max(4, subH * 0.5));
          ctx.font = '600 9px ui-monospace, SFMono-Regular, monospace';
        }
      } else if (bid > 0) {
        const bw = Math.max(2, (bid / maxCob) * barMaxW);
        ctx.fillStyle = 'rgba(20, 184, 166, 0.62)';
        ctx.fillRect(drawRightX + 1, Math.floor(y - cobHalf + 1), bw, Math.max(2, Math.ceil(cobHalf * 2 - 2)));
        if (cobRowH >= 11) {
          ctx.fillStyle = '#99f6e4';
          ctx.fillText(Math.round(bid).toString(), drawRightX + bw + 3, y);
        }
      } else if (ask > 0) {
        const aw = Math.max(2, (ask / maxCob) * barMaxW);
        ctx.fillStyle = 'rgba(244, 63, 94, 0.62)';
        ctx.fillRect(drawRightX + 1, Math.floor(y - cobHalf + 1), aw, Math.max(2, Math.ceil(cobHalf * 2 - 2)));
        if (cobRowH >= 11) {
          ctx.fillStyle = '#fecdd3';
          ctx.fillText(Math.round(ask).toString(), drawRightX + aw + 3, y);
        }
      }
    }
    ctx.fillStyle = 'rgba(148, 163, 184, 0.45)';
    ctx.font = '700 8.5px ui-sans-serif, system-ui, sans-serif';
    ctx.fillText('COB', drawRightX + 6, 10);
    ctx.textBaseline = 'alphabetic';

    // Crisp vertical border between Heatmap and COB strip
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.30)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(drawRightX + 0.5, 0);
    ctx.lineTo(drawRightX + 0.5, h);
    ctx.stroke();

    // 7. Position Avg Entry line (badge positioned right-side before COB to avoid left level pills)
    if (this.position && this.position.qty !== 0 && this.position.avg_cost > 0) {
      const py = this.vp.priceToY(this.position.avg_cost);
      if (py >= 0 && py <= h) {
        ctx.save();
        ctx.strokeStyle = this.position.qty > 0 ? '#22d3ee' : '#fb923c';
        ctx.lineWidth = 2;
        ctx.setLineDash([7, 3]);
        ctx.beginPath();
        ctx.moveTo(0, py);
        ctx.lineTo(drawRightX, py);
        ctx.stroke();
        ctx.restore();
        const lastCol = this.columns.length ? this.columns[this.columns.length - 1] : null;
        const liveMid = (lastCol && lastCol.bbo_bid > 0 && lastCol.bbo_ask > 0)
          ? 0.5 * (lastCol.bbo_bid + lastCol.bbo_ask)
          : Number(this.position.market_price || 0);
        const mult = Number(this.execMultiplier || 1.0);
        const upnl = liveMid > 0
          ? (liveMid - Number(this.position.avg_cost)) * Number(this.position.qty) * mult
          : Number(this.position.unrealized_pnl || 0);
        const avgLabel = `AVG ${this.position.qty > 0 ? '+' : ''}${this.position.qty} @ ${this.position.avg_cost.toFixed(this.vp.decimals)} · Open P&L: ${this._fmtSignedUsd(upnl)}`;
        ctx.font = '700 10px ui-monospace, SFMono-Regular, monospace';
        const aw = ctx.measureText(avgLabel).width + 12;
        const ax = drawRightX - aw - 6;
        ctx.fillStyle = upnl > 0.005 ? '#15803d' : (upnl < -0.005 ? '#b91c1c' : (this.position.qty > 0 ? '#0e7490' : '#c2410c'));
        ctx.fillRect(ax, py - 9, aw, 18);
        ctx.fillStyle = '#f8fafc';
        ctx.fillText(avgLabel, ax + 6, py + 3);
      }
    }

    // 8. Grouped Working Order Horizontal Lines (combine co-located SL1+SL2, drag atomically)
    ctx.font = '700 10px ui-monospace, SFMono-Regular, monospace';
    for (const g of this._groupedOrders()) {
      const isDragged = this.dragOrder && this.dragOrder.tk === g.tk;
      const opx = isDragged && this.dragPreviewPrice != null ? this.dragPreviewPrice : g.price;
      const oy = this.vp.priceToY(opx);
      if (oy < -12 || oy > h + 12) continue;
      const first = g.orders[0];
      const totalQty = g.orders.reduce((acc, o) => acc + (Number(o.qty) || 0), 0);
      const roleTag = g.orders.length > 1
        ? g.orders.map((o) => o.role).join('+')
        : first.role;
      const col = first.role.startsWith('SL') ? '#f87171' : (first.role.startsWith('TP') ? '#4ade80' : (first.action === 'BUY' ? '#38bdf8' : '#fb923c'));
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = isDragged ? 2.4 : 1.5;
      if (isDragged) ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(0, oy);
      ctx.lineTo(drawRightX, oy);
      ctx.stroke();
      ctx.restore();

      const pnlInfo = this._calcOrderPnl(g.orders, opx);
      const pnlSuffix = pnlInfo ? ` · ${pnlInfo.text}` : '';
      const label = `${roleTag} ${first.action} ${totalQty} ${first.order_type} @ ${opx.toFixed(this.vp.decimals)}${pnlSuffix}${isDragged ? ' (DROP)' : ''}`;
      const lw = ctx.measureText(label).width + 12;
      const lx = Math.max(120, drawRightX - lw - 6);
      ctx.fillStyle = col;
      ctx.fillRect(lx, oy - 9, lw, 18);
      ctx.fillStyle = '#070a12';
      ctx.fillText(label, lx + 6, oy + 3);
    }

    // 8b. 2-Step Visual Order Preview (Risk/Reward shaded zones + draggable PRE lines)
    if (this.preview) {
      const p = this.preview;
      const refEntry = p.entry_price != null ? p.entry_price : (p.ref_price || this.vp.anchorPrice);
      const ey = this.vp.priceToY(refEntry);
      if (p.attach_bracket && p.stop_price != null) {
        const sy = this.vp.priceToY(p.stop_price);
        ctx.fillStyle = 'rgba(239, 68, 68, 0.12)';
        ctx.fillRect(0, Math.min(ey, sy), drawRightX, Math.max(2, Math.abs(sy - ey)));
      }
      const rewardPx = p.split && p.tp2_price != null ? p.tp2_price : p.tp1_price;
      if (p.attach_bracket && rewardPx != null) {
        const ty = this.vp.priceToY(rewardPx);
        ctx.fillStyle = 'rgba(34, 197, 94, 0.10)';
        ctx.fillRect(0, Math.min(ey, ty), drawRightX, Math.max(2, Math.abs(ty - ey)));
      }

      ctx.font = '700 10px ui-monospace, SFMono-Regular, monospace';
      for (const hdl of this._previewHandles()) {
        const hy = this.vp.priceToY(hdl.price);
        if (hy < -14 || hy > h + 14) continue;
        ctx.save();
        ctx.strokeStyle = hdl.color;
        ctx.lineWidth = this.dragPreviewField === hdl.field ? 2.6 : 1.7;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(0, hy);
        ctx.lineTo(drawRightX, hy);
        ctx.stroke();
        ctx.restore();

        let extra = '';
        if (hdl.field === 'stop_price') {
          const pts = Math.abs(refEntry - hdl.price);
          extra = ` (${pts.toFixed(this.vp.decimals)} pts · -$${Number(p.risk_dollars || 0).toFixed(2)})`;
        } else if (hdl.field === 'tp1_price') {
          const pts = Math.abs(hdl.price - refEntry);
          const rew = p.split ? Number(p.reward1_dollars || 0) * 0.5 : Number(p.reward1_dollars || 0);
          extra = ` (+${pts.toFixed(this.vp.decimals)} pts · +$${rew.toFixed(2)})`;
        } else if (hdl.field === 'tp2_price') {
          const pts = Math.abs(hdl.price - refEntry);
          const rew = Number(p.reward2_dollars || 0) * 0.5;
          extra = ` (+${pts.toFixed(this.vp.decimals)} pts · +$${rew.toFixed(2)})`;
        }
        const glyph = hdl.draggable === false ? '•' : '↕';
        const pxFmt = `${hdl.approx ? '~' : ''}${hdl.price.toFixed(this.vp.decimals)}`;
        const txt = `${glyph} ${hdl.label} @ ${pxFmt}${extra}`;
        const tw = ctx.measureText(txt).width + 12;
        const tx = Math.max(120, Math.floor((drawRightX - tw) * 0.45));
        ctx.fillStyle = 'rgba(6, 9, 18, 0.92)';
        ctx.fillRect(tx, hy - 9, tw, 18);
        ctx.strokeStyle = hdl.color;
        ctx.lineWidth = 1.4;
        ctx.strokeRect(tx, hy - 9, tw, 18);
        ctx.fillStyle = hdl.color;
        ctx.fillText(txt, tx + 6, hy + 3);
      }
    }

    // 9. Interactive Dashed Crosshair HUD (clean non-overlapping live-Qty banner in pick mode)
    if (this.crosshair && this.crosshair.x >= 0 && this.crosshair.x <= drawRightX) {
      const { x, y, price, histSize } = this.crosshair;
      if (this.pickingSl && this.preview) {
        const refEntry = this.preview.entry_price != null
          ? this.preview.entry_price
          : (this.preview.ref_price || this.vp.anchorPrice);
        const isBuy = this.preview.action === 'BUY';
        const isInvalid = (isBuy && price >= refEntry) || (!isBuy && price <= refEntry);

        if (!isInvalid) {
          const ey = this.vp.priceToY(refEntry);
          ctx.fillStyle = 'rgba(239, 68, 68, 0.06)';
          ctx.fillRect(0, Math.min(ey, y), drawRightX, Math.max(2, Math.abs(y - ey)));
        }

        ctx.save();
        ctx.strokeStyle = isInvalid ? '#f59e0b' : '#ef4444';
        ctx.lineWidth = 1.6;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(drawRightX, y);
        ctx.stroke();
        ctx.restore();

        let pickTxt;
        if (isInvalid) {
          pickTxt = `⚠ ${this.preview.action} SL MUST BE ${isBuy ? 'BELOW' : 'ABOVE'} ${refEntry.toFixed(this.vp.decimals)} (cursor: ${price.toFixed(this.vp.decimals)})`;
        } else {
          const proj = this.cb.onProjectSl ? this.cb.onProjectSl(price) : null;
          pickTxt = proj
            ? `🎯 SET SL @ ${price.toFixed(this.vp.decimals)} · ${Number(proj.stopPts || 0).toFixed(this.vp.decimals)} pts · Qty: ${proj.qty}${proj.qtyCapped ? ' (max)' : ''} ($${proj.perUnitRisk.toFixed(2)}/ct · -$${proj.riskDollars.toFixed(0)})`
            : `🎯 SET SL @ ${price.toFixed(this.vp.decimals)}`;
        }
        ctx.font = '700 10px ui-monospace, SFMono-Regular, monospace';
        const ptw = ctx.measureText(pickTxt).width + 14;
        const ptx = Math.max(10, Math.min(drawRightX - ptw - 10, Math.floor((drawRightX - ptw) * 0.5)));
        const pty = Math.max(28, y - 22);
        ctx.fillStyle = isInvalid ? '#92400e' : '#991b1b';
        ctx.fillRect(ptx, pty, ptw, 18);
        ctx.strokeStyle = isInvalid ? '#f59e0b' : '#f87171';
        ctx.lineWidth = 1;
        ctx.strokeRect(ptx, pty, ptw, 18);
        ctx.fillStyle = '#fff';
        ctx.fillText(pickTxt, ptx + 7, pty + 12.5);
      } else {
        ctx.save();
        ctx.strokeStyle = 'rgba(226, 232, 240, 0.35)';
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.moveTo(0, y);
        ctx.lineTo(drawRightX, y);
        ctx.stroke();
        ctx.restore();

        const lastCol = this.columns[this.columns.length - 1];
        const mid = lastCol && lastCol.bbo_bid && lastCol.bbo_ask ? 0.5 * (lastCol.bbo_bid + lastCol.bbo_ask) : 0;
        const dPts = mid > 0 ? (price - mid) : 0;
        const sizeStr = histSize != null ? `  Book: ${Math.round(histSize)}` : '';
        const hud = `${price.toFixed(this.vp.decimals)}  (${dPts >= 0 ? '+' : ''}${dPts.toFixed(this.vp.decimals)} pts)${sizeStr}`;
        ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
        const tw = ctx.measureText(hud).width + 12;
        const hx = Math.min(drawRightX - tw - 6, x + 10);
        const hy = Math.max(30, y - 22);
        ctx.fillStyle = 'rgba(15, 23, 42, 0.92)';
        ctx.fillRect(hx, hy, tw, 18);
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
        ctx.lineWidth = 1;
        ctx.strokeRect(hx, hy, tw, 18);
        ctx.fillStyle = '#f8fafc';
        ctx.fillText(hud, hx + 6, hy + 12);
      }
    }

    // 10. Multi-event plain-English hover card for detector diamonds
    if (this.hoverEvents && this.hoverEvents.length) {
      const shown = this.hoverEvents.slice(0, 3);
      const padX = 10;
      const padY = 8;
      const itemH = 44;
      const cardGap = 6;
      let maxW = 260;
      const entries = shown.map((ev) => {
        const d = describeEvent(ev);
        const lvl = ev.level_context ? ` · ${ev.level_context}` : '';
        const line1 = `${d.badge}  ${d.shortLabel} [${d.biasWord}] (${ev.score}/100) @ ${Number(ev.price).toFixed(this.vp.decimals)}${lvl}`;
        const line2 = d.meaning;
        const line3 = ev.summary || '';
        ctx.font = '700 11px ui-sans-serif, system-ui, sans-serif';
        maxW = Math.max(maxW, ctx.measureText(line1).width + padX * 2);
        ctx.font = '400 10.5px ui-sans-serif, system-ui, sans-serif';
        maxW = Math.max(maxW, ctx.measureText(line2).width + padX * 2);
        ctx.font = '400 9.5px ui-monospace, SFMono-Regular, monospace';
        maxW = Math.max(maxW, ctx.measureText(line3).width + padX * 2);
        return { d, line1, line2, line3 };
      });
      const cardW = Math.min(drawRightX - 20, maxW);
      const extraNote = this.hoverEvents.length > shown.length ? 16 : 0;
      const cardH = padY * 2 + entries.length * itemH + (entries.length - 1) * cardGap + extraNote;
      const tx = 12;
      const hudEl = document.getElementById('zoneReactionHud');
      let hudBottom = 34;
      if (hudEl && !hudEl.classList.contains('hidden')) {
        hudBottom = Math.max(34, hudEl.offsetTop + hudEl.offsetHeight + 6);
      }
      const ty = Math.min(Math.max(34, hudBottom), Math.max(34, h - cardH - 36));

      ctx.fillStyle = 'rgba(11, 17, 32, 0.96)';
      ctx.fillRect(tx, ty, cardW, cardH);
      ctx.strokeStyle = entries[0].d.color;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(tx, ty, cardW, cardH);

      let cy = ty + padY;
      entries.forEach((item, idx) => {
        if (idx > 0) {
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(tx + padX, cy - cardGap * 0.5);
          ctx.lineTo(tx + cardW - padX, cy - cardGap * 0.5);
          ctx.stroke();
        }
        ctx.font = '700 11px ui-sans-serif, system-ui, sans-serif';
        ctx.fillStyle = item.d.color;
        ctx.fillText(item.line1, tx + padX, cy + 11, cardW - padX * 2);
        ctx.font = '400 10.5px ui-sans-serif, system-ui, sans-serif';
        ctx.fillStyle = '#e2e8f0';
        ctx.fillText(item.line2, tx + padX, cy + 26, cardW - padX * 2);
        ctx.font = '400 9.5px ui-monospace, SFMono-Regular, monospace';
        ctx.fillStyle = '#94a3b8';
        ctx.fillText(item.line3, tx + padX, cy + 39, cardW - padX * 2);
        cy += itemH + cardGap;
      });
      if (extraNote) {
        ctx.font = '600 9.5px ui-sans-serif, system-ui, sans-serif';
        ctx.fillStyle = '#94a3b8';
        ctx.fillText(`+ ${this.hoverEvents.length - shown.length} more event(s) at this coordinate`, tx + padX, cy + 8);
      }
    }
  }
}
