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

import { describeEvent } from './signal_meta.js';

export class PriceViewport {
  constructor() {
    this.anchorPrice = 21450.0;
    this.minTick = 0.25;
    this.decimals = 2;
    this.groupTicks = 1;
    this.rowHeight = 18;
    this.height = 500;
    this.autoCenter = true;
  }

  get stepPrice() {
    return this.minTick * this.groupTicks;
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
}

export class HeatmapCanvas {
  constructor(canvas, viewport, callbacks) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', { alpha: false });
    this.vp = viewport;
    this.cb = callbacks || {};

    this.columns = [];
    this.maxColumns = 440;
    // Coalesced bubbles: { seq, tick, price, buyVol, sellVol, totalVol }
    this.bubbles = [];
    this.bubbleIndex = new Map();
    this.maxBubbles = 1200;

    this.liveBids = [];
    this.liveAsks = [];
    this.events = [];
    this.levels = {};
    this.orders = [];
    this.preview = null; // 2-step preview bracket object
    this.pickingSl = false; // one-click "Set SL on Chart" mode
    this.dragPreviewField = null; // 'entry_price' | 'stop_price' | 'tp1_price' | 'tp2_price'
    this.position = null;

    this.colWidth = 3.2;
    this.cobWidth = 76;
    this.minBubbleSize = 5;
    this.blockThreshold = 50;
    this.showLevels = true;
    this.showBubbles = true;
    this.signalMode = 'key'; // 'key' (score >= 80) | 'all' | 'off'
    this.width = 900;
    this.height = 500;
    this.dpr = window.devicePixelRatio || 1;

    this.dragOrder = null;
    this.dragPreviewPrice = null;
    this.hoverEvents = [];
    this.crosshair = null; // { x, y, price, histSize }
    this.isPanning = false;
    this.panStartY = 0;
    this.panStartAnchor = 0;
    this.colCounter = 0;

    this._bindEvents();
    this.resize();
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
  }

  resetData() {
    this.columns = [];
    this.bubbles = [];
    this.bubbleIndex.clear();
    this.liveBids = [];
    this.liveAsks = [];
    this.colCounter = 0;
  }

  setLiveBook(bids, asks) {
    this.liveBids = bids || [];
    this.liveAsks = asks || [];
  }

  pushColumns(cols) {
    for (const c of cols) {
      c._seq = this.colCounter++;
      this.columns.push(c);
    }
    if (this.columns.length > this.maxColumns) {
      this.columns.splice(0, this.columns.length - this.maxColumns);
    }
  }

  pushTrades(trBatch) {
    const curSeq = Math.max(0, this.colCounter - 1);
    const bucketSeq = Math.floor(curSeq / 2) * 2;
    const step = this.vp.stepPrice;
    for (const t of trBatch) {
      if (t.unreported || t.size <= 0) continue;
      const tk = Math.round(t.price / step);
      const key = `${bucketSeq}:${tk}`;
      let b = this.bubbleIndex.get(key);
      if (!b) {
        b = {
          seq: curSeq,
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
  }

  _visibleEvents() {
    if (this.signalMode === 'off') return [];
    const list = this.signalMode === 'key'
      ? this.events.filter((e) => (e.score || 0) >= 80)
      : this.events;
    return list.slice(-60);
  }

  _lookupHistSize(x, price) {
    if (!this.columns.length) return null;
    const drawRightX = this.width - this.cobWidth;
    if (x < 0 || x > drawRightX) return null;
    const latestSeq = this.columns[this.columns.length - 1]._seq;
    const targetSeq = Math.round(latestSeq - (drawRightX - x) / this.colWidth);
    let col = null;
    for (let i = this.columns.length - 1; i >= 0; i--) {
      if (this.columns[i]._seq <= targetSeq) {
        col = this.columns[i];
        break;
      }
    }
    if (!col || !col.pixels) return null;
    const tol = this.vp.stepPrice * 0.55;
    for (let i = 0; i < col.pixels.length; i++) {
      const px = col.pixels[i];
      if (Math.abs(px[0] - price) <= tol) {
        return px[5] !== undefined ? px[5] : null;
      }
    }
    return 0;
  }

  _groupedOrders() {
    const groups = new Map();
    const step = this.vp.stepPrice;
    for (const o of this.orders) {
      const opx = o.order_type === 'STP' ? o.stop_price : o.limit_price;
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
    if (p.entry_price != null && p.order_type !== 'MKT') {
      list.push({ field: 'entry_price', label: `PRE ${p.action} ${p.qty} ${p.order_type}`, price: p.entry_price, color: p.action === 'BUY' ? '#38bdf8' : '#fb923c' });
    }
    if (p.attach_bracket && p.stop_price != null) {
      list.push({ field: 'stop_price', label: `PRE SL`, price: p.stop_price, color: '#ef4444' });
    }
    if (p.attach_bracket && p.tp1_price != null) {
      list.push({ field: 'tp1_price', label: p.split ? 'PRE TP1' : 'PRE TP', price: p.tp1_price, color: '#22c55e' });
    }
    if (p.attach_bracket && p.split && p.tp2_price != null) {
      list.push({ field: 'tp2_price', label: 'PRE TP2', price: p.tp2_price, color: '#10b981' });
    }
    return list;
  }

  _bindEvents() {
    this.canvas.addEventListener('pointerdown', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const y = e.clientY - rect.top;
      const x = e.clientX - rect.left;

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

      // Check 2-step preview handles first (ENTRY / SL / TP1 / TP2)
      for (const h of this._previewHandles()) {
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

      if (this.signalMode !== 'off') {
        const hits = this._hitTestEvents(x, y);
        if (hits.length && this.cb.onEventClick) {
          this.cb.onEventClick(hits[0]);
          return;
        }
      }

      this.isPanning = true;
      this.panStartY = y;
      this.panStartAnchor = this.vp.anchorPrice;
      this.vp.autoCenter = false;
      if (this.cb.onAutoCenterChange) this.cb.onAutoCenterChange(false);
      this.canvas.setPointerCapture(e.pointerId);
    });

    this.canvas.addEventListener('pointermove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const price = this.vp.yToPrice(y);
      this.crosshair = { x, y, price, histSize: this._lookupHistSize(x, price) };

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
        const dy = y - this.panStartY;
        const dRows = dy / this.vp.rowHeight;
        this.vp.anchorPrice = this.vp.snapPrice(this.panStartAnchor + dRows * this.vp.stepPrice);
        return;
      }

      let cursor = 'crosshair';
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
      this.hoverEvents = this.signalMode !== 'off' ? this._hitTestEvents(x, y) : [];
      if (this.hoverEvents.length) cursor = 'pointer';
      this.canvas.style.cursor = cursor;
    });

    this.canvas.addEventListener('pointerleave', () => {
      this.crosshair = null;
      this.hoverEvents = [];
    });

    const endDrag = () => {
      if (this.dragPreviewField) {
        this.dragPreviewField = null;
        this.canvas.style.cursor = 'crosshair';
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
    };

    this.canvas.addEventListener('pointerup', endDrag);
    this.canvas.addEventListener('pointercancel', endDrag);

    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      if (e.ctrlKey || e.metaKey) {
        this.colWidth = Math.max(1.5, Math.min(10, this.colWidth * (e.deltaY < 0 ? 1.12 : 0.89)));
      } else {
        this.vp.autoCenter = false;
        if (this.cb.onAutoCenterChange) this.cb.onAutoCenterChange(false);
        this.vp.anchorPrice = this.vp.snapPrice(
          this.vp.anchorPrice - Math.sign(e.deltaY) * this.vp.stepPrice * 2
        );
      }
    }, { passive: false });
  }

  _hitTestEvents(x, y) {
    if (!this.columns.length) return [];
    const latestSeq = this.columns[this.columns.length - 1]._seq;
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

    // Subtle horizontal tick grid
    const rowH = this.vp.rowHeight;
    const topPx = this.vp.yToPrice(0);
    const botPx = this.vp.yToPrice(h);
    const step = this.vp.stepPrice;

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.05)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let p = Math.floor(botPx / step) * step; p <= topPx + step; p += step) {
      const y = Math.round(this.vp.priceToY(p)) + 0.5;
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
    }
    ctx.stroke();

    if (!this.columns.length) return;
    const latestSeq = this.columns[this.columns.length - 1]._seq;
    const halfBand = Math.max(1.5, rowH * 0.49);

    // 1. Scrolling Liquidity Heatmap columns
    for (let c = this.columns.length - 1; c >= 0; c--) {
      const col = this.columns[c];
      const x = drawRightX - (latestSeq - col._seq) * this.colWidth;
      if (x + this.colWidth < 0) break;
      const colW = Math.ceil(this.colWidth + 0.6);
      const pxArr = col.pixels;
      for (let i = 0; i < pxArr.length; i++) {
        const [price, r, g, b, intensity] = pxArr[i];
        if (intensity < 0.03) continue;
        const y = this.vp.priceToY(price);
        if (y < -rowH || y > h + rowH) continue;
        ctx.fillStyle = `rgb(${r},${g},${b})`;
        ctx.fillRect(Math.floor(x), Math.floor(y - halfBand), colW, Math.ceil(halfBand * 2));
      }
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

    // 6. Live Current Order Book (COB) Horizontal Depth Strip (replaces dead black gutter)
    ctx.fillStyle = '#090e1a';
    ctx.fillRect(drawRightX, 0, this.cobWidth, h);
    let maxCob = 1;
    for (const [, s] of this.liveBids) if (s > maxCob) maxCob = s;
    for (const [, s] of this.liveAsks) if (s > maxCob) maxCob = s;
    const barMaxW = this.cobWidth - 26;
    ctx.font = '600 9.5px ui-monospace, SFMono-Regular, monospace';
    ctx.textBaseline = 'middle';
    for (const [p, s] of this.liveBids) {
      const y = this.vp.priceToY(p);
      if (y < -rowH || y > h + rowH) continue;
      const bw = Math.max(2, (s / maxCob) * barMaxW);
      ctx.fillStyle = 'rgba(20, 184, 166, 0.62)';
      ctx.fillRect(drawRightX + 1, Math.floor(y - halfBand + 1), bw, Math.max(2, Math.ceil(halfBand * 2 - 2)));
      ctx.fillStyle = '#99f6e4';
      ctx.fillText(Math.round(s).toString(), drawRightX + bw + 3, y);
    }
    for (const [p, s] of this.liveAsks) {
      const y = this.vp.priceToY(p);
      if (y < -rowH || y > h + rowH) continue;
      const bw = Math.max(2, (s / maxCob) * barMaxW);
      ctx.fillStyle = 'rgba(244, 63, 94, 0.62)';
      ctx.fillRect(drawRightX + 1, Math.floor(y - halfBand + 1), bw, Math.max(2, Math.ceil(halfBand * 2 - 2)));
      ctx.fillStyle = '#fecdd3';
      ctx.fillText(Math.round(s).toString(), drawRightX + bw + 3, y);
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
        const avgLabel = `AVG ${this.position.qty > 0 ? '+' : ''}${this.position.qty} @ ${this.position.avg_cost.toFixed(this.vp.decimals)}`;
        ctx.font = '700 10px ui-monospace, SFMono-Regular, monospace';
        const aw = ctx.measureText(avgLabel).width + 12;
        const ax = drawRightX - aw - 6;
        ctx.fillStyle = this.position.qty > 0 ? '#0e7490' : '#c2410c';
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

      const label = `${roleTag} ${first.action} ${totalQty} ${first.order_type} @ ${opx.toFixed(this.vp.decimals)}${isDragged ? ' (DROP)' : ''}`;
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
          const tks = Math.round(Math.abs(refEntry - hdl.price) / this.vp.minTick);
          extra = ` (${tks}t · -$${Number(p.risk_dollars || 0).toFixed(0)})`;
        } else if (hdl.field === 'tp1_price' || hdl.field === 'tp2_price') {
          const tks = Math.round(Math.abs(hdl.price - refEntry) / this.vp.minTick);
          extra = ` (${tks}t)`;
        }
        const txt = `↕ ${hdl.label} @ ${hdl.price.toFixed(this.vp.decimals)}${extra}`;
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
            ? `🎯 SET SL @ ${price.toFixed(this.vp.decimals)} · ${proj.stopTicks}t · Qty: ${proj.qty}${proj.qtyCapped ? ' (max)' : ''} ($${proj.perUnitRisk.toFixed(2)}/ct · -$${proj.riskDollars.toFixed(0)})`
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
        const dTicks = mid > 0 ? Math.round((price - mid) / this.vp.minTick) : 0;
        const sizeStr = histSize != null ? `  Book: ${Math.round(histSize)}` : '';
        const hud = `${price.toFixed(this.vp.decimals)}  (${dTicks >= 0 ? '+' : ''}${dTicks} tks)${sizeStr}`;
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
        const line1 = `${d.badge}  ${d.sideWord} ${d.title} (${ev.score}/100) @ ${Number(ev.price).toFixed(this.vp.decimals)}${lvl}`;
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
      const ty = 34;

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
