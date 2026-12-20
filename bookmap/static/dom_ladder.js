/* 1:1 Pixel-Locked BookTrader DOM Ladder Canvas.
 * Columns: [Wk] [Buy] [BidΔ] [Bid] [Price] [Ask] [AskΔ] [Sell] [VolProfile]
 * Interactions:
 *   - Left-click Buy col: below Ask -> Buy LMT, above Ask -> Buy STP (Shift+Click -> STP LMT)
 *   - Left-click Sell col: above Bid -> Sell LMT, below Bid -> Sell STP
 *   - Right-click any price row -> Cancel working orders at that price level
 *   - Drag working order pill vertically -> In-place `placeOrder` modify on mouse-up
 */

export class DomLadder {
  constructor(canvas, viewport, callbacks) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', { alpha: false });
    this.vp = viewport;
    this.cb = callbacks || {};

    this.width = 430;
    this.height = 500;
    this.dpr = window.devicePixelRatio || 1;

    this.bids = new Map();
    this.asks = new Map();
    this.psBids = new Map();
    this.psAsks = new Map();
    this.fpDelta = new Map(); // priceKey -> rolling 60s delta (buyVol - sellVol)
    this.maxFpDelta = 1;
    this.profile = new Map(); // priceKey -> [buyVol, sellVol, totalVol]
    this.maxProfileVol = 1;
    this.maxBookSize = 1;
    this.bboBid = 0;
    this.bboAsk = 0;
    this.orders = [];
    this.preview = null;
    this.dragPreviewField = null;
    this.position = null;
    this.levels = {};
    this.unfinishedHigh = false;
    this.unfinishedLow = false;

    this.dragOrder = null;
    this.dragPreviewPrice = null;
    this.hoverPrice = null;

    // Fixed column widths summing cleanly inside 430px with right-edge breathing room
    this.cols = {
      wk: [0, 46],
      buy: [46, 72],
      bidDelta: [72, 102],
      bid: [102, 146],
      price: [146, 210],
      ask: [210, 254],
      askDelta: [254, 284],
      sell: [284, 310],
      fpDelta: [310, 354],
      prof: [354, 426],
    };

    this._bindEvents();
    this.resize();
  }

  resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = Math.max(360, Math.floor(rect.width));
    this.height = Math.max(200, Math.floor(rect.height));
    this.canvas.width = Math.floor(this.width * this.dpr);
    this.canvas.height = Math.floor(this.height * this.dpr);
    this.canvas.style.width = `${this.width}px`;
    this.canvas.style.height = `${this.height}px`;
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    // Stretch volume profile column with 4px right-edge margin so digits never clip
    this.cols.prof[1] = this.width - 4;
  }

  _key(price) {
    return Number(price).toFixed(this.vp.decimals);
  }

  updateMarket(frame) {
    this.bboBid = frame.bbo_bid || 0;
    this.bboAsk = frame.bbo_ask || 0;
    this.levels = frame.structural_levels || {};

    this.bids.clear();
    this.asks.clear();
    let maxSz = 1;
    const book = frame.book || {};
    for (const [p, s] of book.bids || []) {
      this.bids.set(this._key(p), s);
      if (s > maxSz) maxSz = s;
    }
    for (const [p, s] of book.asks || []) {
      this.asks.set(this._key(p), s);
      if (s > maxSz) maxSz = s;
    }
    this.maxBookSize = maxSz;

    this.psBids.clear();
    this.psAsks.clear();
    for (const [pk, dv] of Object.entries(book.pull_stack_bids || {})) this.psBids.set(pk, dv);
    for (const [pk, dv] of Object.entries(book.pull_stack_asks || {})) this.psAsks.set(pk, dv);

    this.fpDelta.clear();
    let maxFd = 1;
    for (const [pk, dv] of Object.entries(book.delta_60s || {})) {
      const val = Number(dv) || 0;
      this.fpDelta.set(pk, val);
      if (Math.abs(val) > maxFd) maxFd = Math.abs(val);
    }
    this.maxFpDelta = maxFd;

    this.profile.clear();
    let maxPv = 1;
    const profLevels = (book.profile && book.profile.length) ? book.profile : ((frame.profile && frame.profile.levels) || []);
    for (const [p, bv, sv, tv] of profLevels) {
      this.profile.set(this._key(p), [bv, sv, tv]);
      if (tv > maxPv) maxPv = tv;
    }
    this.maxProfileVol = maxPv;
    if (frame.profile) {
      this.unfinishedHigh = Boolean(frame.profile.unfinished_high);
      this.unfinishedLow = Boolean(frame.profile.unfinished_low);
    }
  }

  _colAt(x) {
    for (const [name, [x0, x1]] of Object.entries(this.cols)) {
      if (x >= x0 && x < x1) return name;
    }
    return 'prof';
  }

  _ordersAtRow(price) {
    const step = this.vp.stepPrice;
    return this.orders.filter((o) => {
      const opx = o.order_type === 'STP' ? o.stop_price : o.limit_price;
      return opx != null && Math.abs(opx - price) < step * 0.55;
    });
  }

  _orderAtRow(price) {
    const list = this._ordersAtRow(price);
    return list.length ? list[0] : null;
  }

  _previewAtRow(price) {
    const p = this.preview;
    if (!p) return null;
    const step = this.vp.stepPrice;
    const check = (field, tag, color) => {
      const val = p[field];
      return val != null && Math.abs(val - price) < step * 0.55 ? { field, tag, color } : null;
    };
    return (
      (p.order_type !== 'MKT' ? check('entry_price', 'P:EN', '#38bdf8') : null) ||
      (p.attach_bracket ? check('stop_price', 'P:SL', '#ef4444') : null) ||
      (p.attach_bracket ? check('tp1_price', 'P:T1', '#22c55e') : null) ||
      (p.attach_bracket && p.split ? check('tp2_price', 'P:T2', '#10b981') : null)
    );
  }

  _bindEvents() {
    this.canvas.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      const rect = this.canvas.getBoundingClientRect();
      const px = this.vp.yToPrice(e.clientY - rect.top);
      if (this.cb.onCancelLevel) this.cb.onCancelLevel(px);
    });

    this.canvas.addEventListener('pointerdown', (e) => {
      if (e.button === 2) return;
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const px = this.vp.yToPrice(y);
      const col = this._colAt(x);

      // Drag 2-step preview pill or working order pill from Wk column
      if (col === 'wk') {
        const pHit = this._previewAtRow(px);
        if (pHit) {
          this.dragPreviewField = pHit.field;
          this.canvas.setPointerCapture(e.pointerId);
          return;
        }
        const hitList = this._ordersAtRow(px);
        if (hitList.length) {
          this.dragOrder = { orders: hitList, price: px };
          this.dragPreviewPrice = px;
          this.canvas.setPointerCapture(e.pointerId);
          return;
        }
      }

      if (col === 'buy' || col === 'bid') {
        const isStop = this.bboAsk > 0 && px >= this.bboAsk;
        const otype = e.shiftKey && isStop ? 'STP LMT' : (isStop ? 'STP' : 'LMT');
        if (this.cb.onPlaceOrder) {
          this.cb.onPlaceOrder({
            action: 'BUY',
            order_type: otype,
            limit_price: otype === 'STP' ? null : px,
            stop_price: isStop ? px : null,
          });
        }
      } else if (col === 'sell' || col === 'ask') {
        const isStop = this.bboBid > 0 && px <= this.bboBid;
        const otype = e.shiftKey && isStop ? 'STP LMT' : (isStop ? 'STP' : 'LMT');
        if (this.cb.onPlaceOrder) {
          this.cb.onPlaceOrder({
            action: 'SELL',
            order_type: otype,
            limit_price: otype === 'STP' ? null : px,
            stop_price: isStop ? px : null,
          });
        }
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const y = e.clientY - rect.top;
      const px = this.vp.yToPrice(y);
      this.hoverPrice = px;
      if (this.dragPreviewField && this.preview) {
        let clamped = px;
        if (this.dragPreviewField === 'stop_price') {
          const refEntry = this.preview.entry_price != null
            ? this.preview.entry_price
            : (this.preview.ref_price || this.vp.anchorPrice);
          const step = this.vp.minTick || this.vp.stepPrice;
          clamped = this.preview.action === 'BUY'
            ? Math.min(px, Number((refEntry - step).toFixed(this.vp.decimals)))
            : Math.max(px, Number((refEntry + step).toFixed(this.vp.decimals)));
        }
        this.preview[this.dragPreviewField] = clamped;
        if (this.cb.onPreviewChange) this.cb.onPreviewChange(this.preview, this.dragPreviewField);
        this.canvas.style.cursor = 'ns-resize';
      } else if (this.dragOrder) {
        this.dragPreviewPrice = px;
        this.canvas.style.cursor = 'ns-resize';
      } else {
        const col = this._colAt(e.clientX - rect.left);
        this.canvas.style.cursor = (col === 'wk' && (this._previewAtRow(px) || this._orderAtRow(px))) ? 'ns-resize' : ((col === 'buy' || col === 'sell' || col === 'bid' || col === 'ask') ? 'pointer' : 'default');
      }
    });

    const finishDrag = () => {
      if (this.dragPreviewField) {
        this.dragPreviewField = null;
        this.canvas.style.cursor = 'default';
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
      this.canvas.style.cursor = 'default';
    };
    this.canvas.addEventListener('pointerup', finishDrag);
    this.canvas.addEventListener('pointercancel', finishDrag);
    this.canvas.addEventListener('pointerleave', () => { this.hoverPrice = null; });
  }

  render() {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const rowH = this.vp.rowHeight;
    const step = this.vp.stepPrice;

    ctx.fillStyle = '#0b101b';
    ctx.fillRect(0, 0, w, h);

    // Header strip at top
    const headerH = 20;
    const topPx = this.vp.yToPrice(headerH);
    const botPx = this.vp.yToPrice(h);

    ctx.font = '600 11px ui-monospace, SFMono-Regular, monospace';
    ctx.textBaseline = 'middle';

    // Price-locked rows
    for (let p = Math.floor(botPx / step) * step; p <= topPx + step; p += step) {
      const price = Number(p.toFixed(this.vp.decimals));
      const y = this.vp.priceToY(price);
      if (y + rowH * 0.5 < headerH || y - rowH * 0.5 > h) continue;
      const yTop = Math.floor(y - rowH * 0.5);
      const pk = this._key(price);

      const isBidRow = this.bboBid > 0 && Math.abs(price - this.bboBid) < step * 0.55;
      const isAskRow = this.bboAsk > 0 && Math.abs(price - this.bboAsk) < step * 0.55;
      const isHover = this.hoverPrice != null && Math.abs(price - this.hoverPrice) < step * 0.55;

      // Row base fill
      if (isHover) {
        ctx.fillStyle = 'rgba(148, 163, 184, 0.16)';
        ctx.fillRect(0, yTop, w, rowH);
      } else if (isBidRow) {
        ctx.fillStyle = 'rgba(34, 197, 94, 0.14)';
        ctx.fillRect(0, yTop, w, rowH);
      } else if (isAskRow) {
        ctx.fillStyle = 'rgba(239, 68, 68, 0.14)';
        ctx.fillRect(0, yTop, w, rowH);
      }

      // Row border
      ctx.fillStyle = 'rgba(148, 163, 184, 0.09)';
      ctx.fillRect(0, yTop + rowH - 1, w, 1);

      // Buy / Sell click tint zones
      ctx.fillStyle = 'rgba(22, 163, 74, 0.07)';
      ctx.fillRect(this.cols.buy[0], yTop, this.cols.buy[1] - this.cols.buy[0], rowH - 1);
      ctx.fillStyle = 'rgba(220, 38, 38, 0.07)';
      ctx.fillRect(this.cols.sell[0], yTop, this.cols.sell[1] - this.cols.sell[0], rowH - 1);

      // Bid Size bar & text
      const bsz = this.bids.get(pk) || 0;
      if (bsz > 0) {
        const bw = Math.min(1, bsz / this.maxBookSize) * (this.cols.bid[1] - this.cols.bid[0] - 2);
        ctx.fillStyle = 'rgba(34, 197, 94, 0.36)';
        ctx.fillRect(this.cols.bid[1] - bw, yTop + 1, bw, rowH - 3);
        ctx.fillStyle = '#dcfce7';
        ctx.textAlign = 'right';
        ctx.fillText(Math.round(bsz).toString(), this.cols.bid[1] - 4, y);
      }

      // Ask Size bar & text
      const asz = this.asks.get(pk) || 0;
      if (asz > 0) {
        const aw = Math.min(1, asz / this.maxBookSize) * (this.cols.ask[1] - this.cols.ask[0] - 2);
        ctx.fillStyle = 'rgba(239, 68, 68, 0.36)';
        ctx.fillRect(this.cols.ask[0], yTop + 1, aw, rowH - 3);
        ctx.fillStyle = '#fee2e2';
        ctx.textAlign = 'left';
        ctx.fillText(Math.round(asz).toString(), this.cols.ask[0] + 4, y);
      }

      // Pull / Stack Delta (Bid & Ask)
      const psb = this.psBids.get(pk) || 0;
      if (Math.abs(psb) >= 1) {
        ctx.fillStyle = psb > 0 ? '#22d3ee' : '#fbbf24';
        ctx.textAlign = 'right';
        ctx.fillText(`${psb > 0 ? '+' : ''}${Math.round(psb)}`, this.cols.bidDelta[1] - 3, y);
      }
      const psa = this.psAsks.get(pk) || 0;
      if (Math.abs(psa) >= 1) {
        ctx.fillStyle = psa > 0 ? '#22d3ee' : '#fbbf24';
        ctx.textAlign = 'left';
        ctx.fillText(`${psa > 0 ? '+' : ''}${Math.round(psa)}`, this.cols.askDelta[0] + 3, y);
      }

      // Price column
      ctx.fillStyle = isBidRow ? '#14532d' : (isAskRow ? '#7f1d1d' : '#111827');
      ctx.fillRect(this.cols.price[0], yTop, this.cols.price[1] - this.cols.price[0], rowH - 1);
      ctx.fillStyle = isBidRow ? '#86efac' : (isAskRow ? '#fca5a5' : '#e2e8f0');
      ctx.textAlign = 'center';
      ctx.fillText(pk, (this.cols.price[0] + this.cols.price[1]) * 0.5, y);

      // Position avg marker on Price col
      if (this.position && this.position.qty !== 0 && Math.abs(this.position.avg_cost - price) < step * 0.55) {
        ctx.strokeStyle = this.position.qty > 0 ? '#22d3ee' : '#fb923c';
        ctx.lineWidth = 2;
        ctx.strokeRect(this.cols.price[0] + 1, yTop + 1, this.cols.price[1] - this.cols.price[0] - 2, rowH - 3);
      }

      // 2-Step preview badge in Wk column (draggable!)
      const pRow = this._previewAtRow(price);
      if (pRow) {
        ctx.fillStyle = 'rgba(6, 9, 18, 0.9)';
        ctx.fillRect(this.cols.wk[0] + 2, yTop + 2, this.cols.wk[1] - this.cols.wk[0] - 4, rowH - 4);
        ctx.strokeStyle = pRow.color;
        ctx.lineWidth = 1.4;
        ctx.strokeRect(this.cols.wk[0] + 2, yTop + 2, this.cols.wk[1] - this.cols.wk[0] - 4, rowH - 4);
        ctx.fillStyle = pRow.color;
        ctx.font = '700 8.5px ui-monospace, SFMono-Regular, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(pRow.tag, (this.cols.wk[0] + this.cols.wk[1]) * 0.5, y);
        ctx.font = '600 11px ui-monospace, SFMono-Regular, monospace';
      }

      // Grouped working order pill in Wk column (shows SL×2:20 when co-located)
      const rowOrders = this._ordersAtRow(price);
      if (rowOrders.length) {
        const ord = rowOrders[0];
        const totalQty = rowOrders.reduce((acc, o) => acc + (Number(o.qty) || 0), 0);
        const isDragged = this.dragOrder && this.dragOrder.orders && this.dragOrder.orders.some((o) => o.order_id === ord.order_id);
        const pCol = ord.role.startsWith('SL') ? '#ef4444' : (ord.role.startsWith('TP') ? '#22c55e' : '#38bdf8');
        const baseRole = ord.role.replace(/[0-9]+$/, '');
        const tag = rowOrders.length > 1 ? `${baseRole}×${rowOrders.length}:${totalQty}` : `${ord.role}:${totalQty}`;
        ctx.fillStyle = isDragged ? '#facc15' : pCol;
        ctx.fillRect(this.cols.wk[0] + 2, yTop + 2, this.cols.wk[1] - this.cols.wk[0] - 4, rowH - 4);
        ctx.fillStyle = '#070a12';
        ctx.font = '700 8.5px ui-monospace, SFMono-Regular, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(tag, (this.cols.wk[0] + this.cols.wk[1]) * 0.5, y);
        ctx.font = '600 11px ui-monospace, SFMono-Regular, monospace';
      }

      // Rolling 60s Delta-at-Price (who just got trapped at THIS test of the level)
      const fd = this.fpDelta.get(pk) || 0;
      if (Math.abs(fd) >= 1) {
        const fw = this.cols.fpDelta[1] - this.cols.fpDelta[0] - 2;
        const barW = Math.min(1, Math.abs(fd) / this.maxFpDelta) * fw;
        ctx.fillStyle = fd > 0 ? 'rgba(34, 197, 94, 0.28)' : 'rgba(239, 68, 68, 0.28)';
        ctx.fillRect(this.cols.fpDelta[0] + 1, yTop + 2, barW, rowH - 4);
        ctx.fillStyle = fd > 0 ? '#4ade80' : '#f87171';
        ctx.font = '600 9.5px ui-monospace, SFMono-Regular, monospace';
        ctx.textAlign = 'right';
        ctx.fillText(`${fd > 0 ? '+' : ''}${Math.round(fd)}`, this.cols.fpDelta[1] - 3, y);
        ctx.font = '600 11px ui-monospace, SFMono-Regular, monospace';
      }

      // Volume Profile + Bid/Ask imbalance highlight
      const prof = this.profile.get(pk);
      if (prof) {
        const [bv, sv, tv] = prof;
        const pw = this.cols.prof[1] - this.cols.prof[0] - 4;
        const barW = Math.min(1, tv / this.maxProfileVol) * pw;
        const buyRatio = tv > 0 ? bv / tv : 0.5;
        ctx.fillStyle = 'rgba(34, 197, 94, 0.35)';
        ctx.fillRect(this.cols.prof[0] + 2, yTop + 2, barW * buyRatio, rowH - 4);
        ctx.fillStyle = 'rgba(239, 68, 68, 0.35)';
        ctx.fillRect(this.cols.prof[0] + 2 + barW * buyRatio, yTop + 2, barW * (1 - buyRatio), rowH - 4);

        const poc = this.levels.POC;
        if (poc && Math.abs(poc - price) < step * 0.55) {
          ctx.strokeStyle = '#f97316';
          ctx.lineWidth = 1.2;
          ctx.strokeRect(this.cols.prof[0] + 1, yTop + 1, pw + 2, rowH - 2);
        }
        ctx.fillStyle = '#cbd5e1';
        ctx.font = '500 9px ui-monospace, SFMono-Regular, monospace';
        ctx.textAlign = 'right';
        ctx.fillText(Math.round(tv).toString(), this.width - 8, y);
        ctx.font = '600 11px ui-monospace, SFMono-Regular, monospace';
      }

      // Unfinished business marker at HOD / LOD
      if (this.unfinishedHigh && this.levels.HOD && Math.abs(this.levels.HOD - price) < step * 0.55) {
        ctx.fillStyle = '#facc15';
        ctx.fillRect(this.cols.price[0] + 2, yTop + 2, 4, rowH - 4);
      }
      if (this.unfinishedLow && this.levels.LOD && Math.abs(this.levels.LOD - price) < step * 0.55) {
        ctx.fillStyle = '#facc15';
        ctx.fillRect(this.cols.price[0] + 2, yTop + 2, 4, rowH - 4);
      }
    }

    // Drag preview indicator
    if (this.dragOrder && this.dragPreviewPrice != null) {
      const py = this.vp.priceToY(this.dragPreviewPrice);
      ctx.strokeStyle = '#facc15';
      ctx.lineWidth = 2;
      ctx.strokeRect(2, py - rowH * 0.5, w - 4, rowH);
    }

    // Sticky Column Header
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, w, headerH);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '700 9px ui-sans-serif, system-ui, sans-serif';
    ctx.textAlign = 'center';
    const headers = [
      ['wk', 'WK'], ['buy', 'BUY'], ['bidDelta', 'Δ'], ['bid', 'BID'],
      ['price', 'PRICE'], ['ask', 'ASK'], ['askDelta', 'Δ'], ['sell', 'SELL'],
      ['fpDelta', '60sΔ'], ['prof', 'VOL'],
    ];
    for (const [k, label] of headers) {
      const [x0, x1] = this.cols[k];
      ctx.fillText(label, (x0 + x1) * 0.5, headerH * 0.5 + 1);
    }
    ctx.fillStyle = 'rgba(148,163,184,0.35)';
    ctx.fillRect(0, headerH - 1, w, 1);

    // Vertical column separators
    ctx.fillStyle = 'rgba(148, 163, 184, 0.14)';
    for (const [, [x0]] of Object.entries(this.cols)) {
      if (x0 > 0) ctx.fillRect(x0, headerH, 1, h - headerH);
    }
  }
}
