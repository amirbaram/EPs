/* Multi-TF Candlestick Chart Engine (TradingView Lightweight Charts 4.1.1 + Canvas fallback)
 * with interactive on-chart Order Drag-Modify, 2-Step Preview lines & Click-Stop picking.
 */

export class LiveChartEngine {
  constructor(container, overlayCanvas, callbacks) {
    this.container = container;
    this.overlay = overlayCanvas;
    this.octx = overlayCanvas.getContext('2d');
    this.cb = callbacks || {};

    this.chart = null;
    this.useFallback = false;
    this.fallbackCanvas = null;
    this.fctx = null;

    this.candleSeries = null;
    this.volSeries = null;
    this.vwapSeries = null;
    this.maSeriesMap = new Map(); // id -> { series, meta }
    this.avwapSeriesMap = new Map(); // id -> { series, meta, pv, vv, lastBarTime }

    this.symbol = '';
    this.tf = '5m';
    this.bars = [];
    this.overlays = {};
    this.levels = {};
    this.owlVolByTime = new Map();
    this.orders = [];
    this.position = null;
    this.preview = null;
    this.minTick = 0.01;
    this.decimals = 2;

    this.showVwap = true;
    this.showLevels = true;
    this.showOwlVolume = true;
    this.showBidAsk = true;

    this.pickingStopSide = null; // 'BUY' | 'SELL' | null
    this.pickingAvwap = false;
    this.dragState = null; // { kind: 'order'|'preview', field, orders, price }
    this.hoverX = null;
    this.hoverY = null;
    this.hoverPrice = null;

    this.width = 800;
    this.height = 500;
    this.priceLines = [];
    this.bidLine = null;
    this.askLine = null;
    this._fallbackRange = { min: 0, max: 100 };

    this._initEngine();
    this._bindEvents();
    this.resize();
    this._rafLoop();
  }

  _initEngine() {
    if (window.LightweightCharts && typeof window.LightweightCharts.createChart === 'function') {
      try {
        this.chart = window.LightweightCharts.createChart(this.container, {
          layout: { background: { color: '#060912' }, textColor: '#cbd5e1', fontSize: 11 },
          grid: {
            vertLines: { color: 'rgba(148, 163, 184, 0.06)' },
            horzLines: { color: 'rgba(148, 163, 184, 0.08)' },
          },
          crosshair: { mode: 0 },
          rightPriceScale: { borderColor: 'rgba(148, 163, 184, 0.25)', scaleMargins: { top: 0.08, bottom: 0.22 } },
          timeScale: { borderColor: 'rgba(148, 163, 184, 0.25)', timeVisible: true, secondsVisible: false },
        });
        this.candleSeries = this.chart.addCandlestickSeries({
          upColor: '#22c55e',
          downColor: '#ef4444',
          borderUpColor: '#22c55e',
          borderDownColor: '#ef4444',
          wickUpColor: '#22c55e',
          wickDownColor: '#ef4444',
        });
        this.volSeries = this.chart.addHistogramSeries({
          priceFormat: { type: 'volume' },
          priceScaleId: '',
        });
        this.volSeries.priceScale().applyOptions({ scaleMargins: { top: 0.8, bottom: 0 } });
        this.vwapSeries = this.chart.addLineSeries({ color: '#22d3ee', lineWidth: 1.4, lineStyle: 2, priceLineVisible: false, lastValueVisible: false });

        this.chart.subscribeCrosshairMove((param) => {
          if (param && param.seriesData && this.candleSeries && this.cb.onHoverBar) {
            const bar = param.seriesData.get(this.candleSeries);
            const getVal = (ser) => {
              if (!ser) return null;
              const d = param.seriesData.get(ser);
              return (d && d.value != null) ? Number(d.value) : null;
            };
            if (bar) {
              const mas = {};
              for (const [id, entry] of this.maSeriesMap.entries()) {
                mas[id] = getVal(entry.series);
              }
              const avwaps = {};
              for (const [id, entry] of this.avwapSeriesMap.entries()) {
                avwaps[id] = getVal(entry.series);
              }
              this.cb.onHoverBar(bar, { mas, avwaps, vwap: getVal(this.vwapSeries) });
            }
          }
        });
        this.useFallback = false;
        return;
      } catch {
        this.chart = null;
      }
    }
    this.useFallback = true;
    this.fallbackCanvas = document.createElement('canvas');
    this.fallbackCanvas.style.cssText = 'width:100%;height:100%;display:block;';
    this.container.appendChild(this.fallbackCanvas);
    this.fctx = this.fallbackCanvas.getContext('2d');
  }

  resize() {
    const rect = this.container.getBoundingClientRect();
    this.width = Math.max(200, Math.floor(rect.width));
    this.height = Math.max(200, Math.floor(rect.height));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.overlay.width = Math.floor(this.width * dpr);
    this.overlay.height = Math.floor(this.height * dpr);
    this.overlay.style.width = `${this.width}px`;
    this.overlay.style.height = `${this.height}px`;
    this.octx.setTransform(dpr, 0, 0, dpr, 0, 0);

    if (this.chart) {
      this.chart.applyOptions({ width: this.width, height: this.height });
    } else if (this.fallbackCanvas) {
      this.fallbackCanvas.width = Math.floor(this.width * dpr);
      this.fallbackCanvas.height = Math.floor(this.height * dpr);
      this.fctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
  }

  snap(price) {
    const mt = this.minTick || 0.01;
    return Number((Math.round(Number(price) / mt) * mt).toFixed(this.decimals));
  }

  priceToY(price) {
    if (this.chart && this.candleSeries) {
      const y = this.candleSeries.priceToCoordinate(price);
      return y != null ? y : null;
    }
    const { min, max } = this._fallbackRange;
    const span = Math.max(this.minTick, max - min);
    return 24 + (1 - (price - min) / span) * (this.height - 64);
  }

  yToPrice(y) {
    if (this.chart && this.candleSeries) {
      const p = this.candleSeries.coordinateToPrice(y);
      return p != null ? this.snap(p) : null;
    }
    const { min, max } = this._fallbackRange;
    const span = Math.max(this.minTick, max - min);
    const frac = 1 - (y - 24) / Math.max(1, this.height - 64);
    return this.snap(min + frac * span);
  }

  _clearQuoteLines() {
    if (!this.candleSeries) return;
    if (this.bidLine) {
      try { this.candleSeries.removePriceLine(this.bidLine); } catch { /* ignore */ }
      this.bidLine = null;
    }
    if (this.askLine) {
      try { this.candleSeries.removePriceLine(this.askLine); } catch { /* ignore */ }
      this.askLine = null;
    }
  }

  _clearLevelLines() {
    if (!this.candleSeries) return;
    for (const pl of this.priceLines) {
      try { this.candleSeries.removePriceLine(pl); } catch { /* ignore */ }
    }
    this.priceLines = [];
  }

  resetAutoScale() {
    if (!this.chart || !this.candleSeries) return;
    try {
      this.chart.priceScale('right').applyOptions({
        autoScale: true,
        scaleMargins: { top: 0.08, bottom: 0.22 },
      });
      this.candleSeries.priceScale().applyOptions({ autoScale: true });
    } catch { /* ignore */ }
  }

  updateQuoteLines(bid, ask) {
    if (!this.showBidAsk) {
      this._clearQuoteLines();
      return;
    }
    if (!this.candleSeries || !this.bars.length) return;
    const ref = Number(this.bars[this.bars.length - 1].close || 0);
    const sane = (v) => v > 0 && (ref <= 0 || (v >= ref * 0.2 && v <= ref * 5.0));

    if (sane(bid)) {
      if (!this.bidLine) {
        this.bidLine = this.candleSeries.createPriceLine({
          price: Number(bid),
          color: 'rgba(34, 197, 94, 0.85)',
          lineWidth: 1,
          lineStyle: 3, // dotted
          axisLabelVisible: true,
          title: 'BID',
        });
      } else {
        this.bidLine.applyOptions({ price: Number(bid) });
      }
    } else if (this.bidLine) {
      try { this.candleSeries.removePriceLine(this.bidLine); } catch { /* ignore */ }
      this.bidLine = null;
    }

    if (sane(ask)) {
      if (!this.askLine) {
        this.askLine = this.candleSeries.createPriceLine({
          price: Number(ask),
          color: 'rgba(239, 68, 68, 0.85)',
          lineWidth: 1,
          lineStyle: 3, // dotted
          axisLabelVisible: true,
          title: 'ASK',
        });
      } else {
        this.askLine.applyOptions({ price: Number(ask) });
      }
    } else if (this.askLine) {
      try { this.candleSeries.removePriceLine(this.askLine); } catch { /* ignore */ }
      this.askLine = null;
    }
  }

  _clearDynamicSeries(map) {
    if (!this.chart) return;
    for (const entry of map.values()) {
      try { this.chart.removeSeries(entry.series); } catch { /* ignore */ }
    }
    map.clear();
  }

  latestOverlayValues() {
    const last = (arr) => (arr && arr.length ? Number(arr[arr.length - 1].value) : null);
    const mas = {};
    for (const [id, entry] of Object.entries(this.overlays.mas || {})) {
      mas[id] = last(entry.points);
    }
    const avwaps = {};
    for (const entry of this.overlays.avwaps || []) {
      avwaps[entry.id] = last(entry.points);
    }
    return { mas, avwaps, vwap: last(this.overlays.vwap) };
  }

  getActiveLegendMeta() {
    const maList = Object.values(this.overlays.mas || {}).map((m) => ({
      id: m.id, label: m.label, color: m.color,
    }));
    const avList = (this.overlays.avwaps || []).map((a) => ({
      id: a.id, label: a.label, color: a.color, anchor_ts: a.anchor_ts,
    }));
    return { mas: maList, avwaps: avList };
  }

  setData(payload) {
    const prevSym = this.symbol;
    this.symbol = payload.symbol || this.symbol;
    this.tf = payload.tf || this.tf;
    this.bars = payload.bars || [];
    this.overlays = payload.overlays || {};
    this.levels = payload.levels || {};
    const spec = payload.instrument || {};
    this.minTick = spec.min_tick || 0.01;
    this.decimals = spec.price_decimals != null ? spec.price_decimals : 2;
    if (payload.indicator_config) {
      this.showVwap = Boolean(payload.indicator_config.show_vwap);
      this.showLevels = Boolean(payload.indicator_config.show_levels);
      this.showOwlVolume = Boolean(payload.indicator_config.show_owl_volume);
      this.showBidAsk = payload.indicator_config.show_bid_ask !== false;
    }

    this.owlVolByTime.clear();
    for (const item of (this.overlays.owl_volume || [])) {
      this.owlVolByTime.set(Number(item.time), item);
    }

    if (this.chart && this.candleSeries) {
      this._clearQuoteLines();
      this._clearLevelLines();
      if (prevSym !== this.symbol) {
        this.vwapSeries.setData([]);
        this._clearDynamicSeries(this.maSeriesMap);
        this._clearDynamicSeries(this.avwapSeriesMap);
      }
      this.candleSeries.applyOptions({
        priceFormat: { type: 'price', precision: this.decimals, minMove: this.minTick },
      });
      this.candleSeries.setData(this.bars);
      this._applyVolumeData();
      this._applyOverlays();
      this._applyLevelPriceLines();
      this.resetAutoScale();
      if (this.bars.length > 180) {
        this.chart.timeScale().setVisibleLogicalRange({
          from: this.bars.length - 160,
          to: this.bars.length + 6,
        });
      } else {
        this.chart.timeScale().fitContent();
      }
      requestAnimationFrame(() => this.resetAutoScale());
    } else if (this.bars.length) {
      const lows = this.bars.slice(-120).map((b) => b.low);
      const highs = this.bars.slice(-120).map((b) => b.high);
      const pad = Math.max(this.minTick * 4, (Math.max(...highs) - Math.min(...lows)) * 0.12);
      this._fallbackRange = { min: Math.min(...lows) - pad, max: Math.max(...highs) + pad };
    }
  }

  _applyVolumeData() {
    if (!this.volSeries) return;
    const useOwl = this.showOwlVolume && this.tf === '1D' && this.owlVolByTime.size > 0;
    this.volSeries.setData(
      this.bars.map((b) => {
        const owl = useOwl ? this.owlVolByTime.get(Number(b.time)) : null;
        return {
          time: b.time,
          value: b.volume || 0,
          color: owl ? owl.color : (b.close >= b.open ? 'rgba(34,197,94,0.32)' : 'rgba(239,68,68,0.32)'),
        };
      }),
    );
  }

  _applyOverlays() {
    if (!this.chart) return;
    // Dynamic MAs
    const masDict = this.overlays.mas || {};
    for (const [id, entry] of [...this.maSeriesMap.entries()]) {
      if (!masDict[id]) {
        try { this.chart.removeSeries(entry.series); } catch { /* ignore */ }
        this.maSeriesMap.delete(id);
      }
    }
    for (const [id, m] of Object.entries(masDict)) {
      let entry = this.maSeriesMap.get(id);
      if (!entry) {
        const ser = this.chart.addLineSeries({
          color: m.color || '#38bdf8',
          lineWidth: m.period >= 150 ? 1.7 : 1.4,
          priceLineVisible: false,
          lastValueVisible: false,
        });
        entry = { series: ser, meta: m };
        this.maSeriesMap.set(id, entry);
      } else {
        entry.series.applyOptions({ color: m.color || '#38bdf8', lineWidth: m.period >= 150 ? 1.7 : 1.4 });
        entry.meta = m;
      }
      entry.series.setData(m.points || []);
    }

    // Session VWAP
    this.vwapSeries.setData(this.showVwap ? (this.overlays.vwap || []) : []);

    // Per-symbol Anchored VWAPs
    const avList = this.overlays.avwaps || [];
    const keepAv = new Set(avList.map((a) => a.id));
    for (const [id, entry] of [...this.avwapSeriesMap.entries()]) {
      if (!keepAv.has(id)) {
        try { this.chart.removeSeries(entry.series); } catch { /* ignore */ }
        this.avwapSeriesMap.delete(id);
      }
    }
    for (const a of avList) {
      let entry = this.avwapSeriesMap.get(a.id);
      if (!entry) {
        const ser = this.chart.addLineSeries({
          color: a.color || '#e879f9',
          lineWidth: 1.8,
          priceLineVisible: true,
          lastValueVisible: true,
          title: a.label || 'AVWAP',
        });
        entry = { series: ser, meta: a, pv: 0, vv: 0 };
        this.avwapSeriesMap.set(a.id, entry);
      } else {
        entry.series.applyOptions({ color: a.color || '#e879f9', title: a.label || 'AVWAP' });
        entry.meta = a;
      }
      entry.series.setData(a.points || []);
      // Seed running sums for live bar updates
      let pv = 0; let vv = 0;
      for (const b of this.bars) {
        if (b.time < a.anchor_ts) continue;
        const typ = (Number(b.high) + Number(b.low) + Number(b.close)) / 3;
        const v = Number(b.volume || 0);
        if (v > 0) { pv += typ * v; vv += v; }
      }
      entry.pv = pv; entry.vv = vv;
    }
  }

  _applyLevelPriceLines() {
    if (!this.candleSeries) return;
    this._clearLevelLines();
    if (!this.showLevels || !this.bars.length) return;
    const ref = Number(this.bars[this.bars.length - 1].close || 0);
    const colors = {
      EP_D1H: '#22d3ee',
      EP_D1L: '#fb7185',
      PDH: '#c084fc',
      PDL: '#a78bfa',
      PDC: '#94a3b8',
      PMH: '#34d399',
      PML: '#fb7185',
      HOD: '#4ade80',
      LOD: '#f87171',
      '52WH': '#f59e0b',
    };
    for (const [name, pxRaw] of Object.entries(this.levels || {})) {
      const px = Number(pxRaw);
      if (!px || !colors[name]) continue;
      if (ref > 0 && (px < ref * 0.2 || px > ref * 5.0)) continue;
      const pl = this.candleSeries.createPriceLine({
        price: px,
        color: colors[name],
        lineWidth: 1,
        lineStyle: name === 'PDC' ? 1 : 2,
        axisLabelVisible: true,
        title: name,
      });
      this.priceLines.push(pl);
    }
  }

  setOverlayFlags({ vwap, levels, owlVolume, bidAsk }) {
    if (vwap !== undefined) this.showVwap = Boolean(vwap);
    if (levels !== undefined) this.showLevels = Boolean(levels);
    if (owlVolume !== undefined) this.showOwlVolume = Boolean(owlVolume);
    if (bidAsk !== undefined) {
      this.showBidAsk = Boolean(bidAsk);
      if (!this.showBidAsk) this._clearQuoteLines();
    }
    this._applyVolumeData();
    this._applyOverlays();
    this._applyLevelPriceLines();
  }

  getVisibleExtremeAnchor(kind = 'low') {
    if (!this.bars.length) return null;
    let from = 0;
    let to = this.bars.length - 1;
    if (this.chart) {
      const vr = this.chart.timeScale().getVisibleLogicalRange();
      if (vr) {
        from = Math.max(0, Math.floor(vr.from));
        to = Math.min(this.bars.length - 1, Math.ceil(vr.to));
      }
    }
    let best = this.bars[from];
    for (let i = from; i <= to; i++) {
      const b = this.bars[i];
      if (!b) continue;
      if (kind === 'high' ? b.high > best.high : b.low < best.low) best = b;
    }
    return best;
  }

  _barAtX(x) {
    if (!this.bars.length) return null;
    if (this.chart) {
      const lg = this.chart.timeScale().coordinateToLogical(x);
      if (lg != null && !Number.isNaN(lg)) {
        const idx = Math.max(0, Math.min(this.bars.length - 1, Math.round(lg)));
        return this.bars[idx];
      }
    }
    return this.bars[this.bars.length - 1];
  }

  updateLiveBar(bar) {
    if (!bar || !bar.time) return;
    if (this.bars.length && this.bars[this.bars.length - 1].time === bar.time) {
      this.bars[this.bars.length - 1] = bar;
    } else {
      this.bars.push(bar);
      if (this.bars.length > 3000) this.bars.shift();
    }
    if (this.candleSeries) {
      try {
        this.candleSeries.update(bar);
        this.volSeries.update({
          time: bar.time,
          value: bar.volume || 0,
          color: bar.close >= bar.open ? 'rgba(34,197,94,0.32)' : 'rgba(239,68,68,0.32)',
        });
        for (const entry of this.avwapSeriesMap.values()) {
          if (bar.time < entry.meta.anchor_ts) continue;
          const typ = (Number(bar.high) + Number(bar.low) + Number(bar.close)) / 3;
          const v = Number(bar.volume || 0);
          const val = (entry.vv + v) > 0 ? (entry.pv + typ * v) / (entry.vv + v) : typ;
          entry.series.update({ time: bar.time, value: Number(val.toFixed(4)) });
        }
      } catch { /* ignore out-of-order bar */ }
    }
  }

  setInteractiveMode(active) {
    this.overlay.style.pointerEvents = active ? 'auto' : 'none';
  }

  _handles() {
    const list = [];
    const p = this.preview;
    if (p) {
      if (p.entry_price != null && p.order_type !== 'MKT') {
        list.push({ kind: 'preview', field: 'entry_price', label: `PRE ${p.action} ${p.qty}`, price: p.entry_price, color: p.action === 'BUY' ? '#38bdf8' : '#fb923c' });
      }
      if (p.attach_bracket && p.stop_price != null) {
        list.push({ kind: 'preview', field: 'stop_price', label: `PRE SL`, price: p.stop_price, color: '#ef4444' });
      }
      if (p.attach_bracket && p.tp1_price != null) {
        list.push({ kind: 'preview', field: 'tp1_price', label: p.split ? 'PRE TP1' : 'PRE TP', price: p.tp1_price, color: '#22c55e' });
      }
      if (p.attach_bracket && p.split && p.tp2_price != null) {
        list.push({ kind: 'preview', field: 'tp2_price', label: 'PRE TP2', price: p.tp2_price, color: '#10b981' });
      }
    }
    // Group working orders at same rounded price
    const groups = new Map();
    for (const o of this.orders || []) {
      const opx = o.order_type === 'STP' ? o.stop_price : o.limit_price;
      if (!opx) continue;
      const key = this.snap(opx);
      if (!groups.has(key)) groups.set(key, { price: key, orders: [] });
      groups.get(key).orders.push(o);
    }
    for (const g of groups.values()) {
      const first = g.orders[0];
      const qty = g.orders.reduce((s, o) => s + Number(o.qty || 0), 0);
      const tag = g.orders.length > 1 ? g.orders.map((o) => o.role).join('+') : first.role;
      const color = first.role.startsWith('SL') ? '#f87171' : (first.role.startsWith('TP') ? '#4ade80' : '#38bdf8');
      list.push({ kind: 'order', orders: g.orders, label: `${tag} ${first.action} ${qty}`, price: g.price, color });
    }
    return list;
  }

  _hitHandle(y) {
    for (const h of this._handles()) {
      const hy = this.priceToY(h.price);
      if (hy != null && Math.abs(y - hy) <= 9) return h;
    }
    return null;
  }

  _bindEvents() {
    // Allow Alt+Click directly on chart wrapper even when overlay pointer-events are off
    this.container.parentElement.addEventListener('pointerdown', (e) => {
      if (!e.altKey && !this.pickingStopSide) return;
      const rect = this.overlay.getBoundingClientRect();
      const y = e.clientY - rect.top;
      const px = this.yToPrice(y);
      if (px != null && this.cb.onStopPicked) {
        e.preventDefault();
        e.stopPropagation();
        this.cb.onStopPicked(this.pickingStopSide || 'BUY', px);
      }
    }, true);

    this.container.parentElement.addEventListener('pointermove', (e) => {
      const rect = this.overlay.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      if (this.pickingStopSide || this.pickingAvwap || this.dragState) {
        this.hoverX = x;
        this.hoverY = y;
        this.hoverPrice = this.yToPrice(y);
      } else {
        this.hoverX = null;
        this.hoverY = null;
        this.hoverPrice = null;
      }
      // Enable overlay pointer capture when hovering near a draggable handle
      const hit = this._hitHandle(y);
      this.setInteractiveMode(Boolean(this.pickingStopSide || this.pickingAvwap || this.dragState || hit));
      this.overlay.style.cursor = (this.pickingStopSide || this.pickingAvwap) ? 'crosshair' : (hit || this.dragState ? 'ns-resize' : 'default');
    });

    this.overlay.addEventListener('pointerdown', (e) => {
      const rect = this.overlay.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      if (this.pickingAvwap) {
        const bar = this._barAtX(x);
        if (bar && this.cb.onAvwapPicked) this.cb.onAvwapPicked(bar);
        return;
      }
      if (this.pickingStopSide) {
        const px = this.yToPrice(y);
        if (px != null && this.cb.onStopPicked) this.cb.onStopPicked(this.pickingStopSide, px);
        return;
      }
      const hit = this._hitHandle(y);
      if (hit) {
        this.dragState = { ...hit, origPrice: hit.price, curPrice: hit.price };
        this.overlay.setPointerCapture(e.pointerId);
      }
    });

    this.overlay.addEventListener('pointermove', (e) => {
      if (!this.dragState) return;
      const rect = this.overlay.getBoundingClientRect();
      const px = this.yToPrice(e.clientY - rect.top);
      if (px == null) return;
      this.dragState.curPrice = px;
      if (this.dragState.kind === 'preview' && this.preview && this.cb.onPreviewDrag) {
        this.cb.onPreviewDrag(this.dragState.field, px);
      }
    });

    const endDrag = () => {
      if (this.dragState && this.dragState.kind === 'order' && this.dragState.curPrice !== this.dragState.origPrice) {
        if (this.cb.onOrdersModifyBatch) this.cb.onOrdersModifyBatch(this.dragState.orders, this.dragState.curPrice);
      }
      this.dragState = null;
      this.setInteractiveMode(Boolean(this.pickingStopSide));
    };
    this.overlay.addEventListener('pointerup', endDrag);
    this.overlay.addEventListener('pointercancel', endDrag);
  }

  _drawFallback() {
    if (!this.fctx || !this.bars.length) return;
    const ctx = this.fctx;
    const w = this.width;
    const h = this.height;
    ctx.fillStyle = '#060912';
    ctx.fillRect(0, 0, w, h);
    const slice = this.bars.slice(-120);
    const bw = Math.max(2, (w - 64) / slice.length);
    slice.forEach((b, i) => {
      const x = 8 + i * bw;
      const yo = this.priceToY(b.open);
      const yc = this.priceToY(b.close);
      const yh = this.priceToY(b.high);
      const yl = this.priceToY(b.low);
      const col = b.close >= b.open ? '#22c55e' : '#ef4444';
      ctx.strokeStyle = col;
      ctx.beginPath();
      ctx.moveTo(x + bw * 0.5, yh);
      ctx.lineTo(x + bw * 0.5, yl);
      ctx.stroke();
      ctx.fillStyle = col;
      ctx.fillRect(x + 1, Math.min(yo, yc), Math.max(1.5, bw - 2), Math.max(1, Math.abs(yc - yo)));
    });
  }

  _drawOverlay() {
    const ctx = this.octx;
    const w = this.width;
    const h = this.height;
    ctx.clearRect(0, 0, w, h);
    const rightX = w - 68;

    // Position AVG line
    if (this.position && this.position.qty !== 0 && this.position.avg_cost > 0) {
      const py = this.priceToY(this.position.avg_cost);
      if (py != null && py >= 0 && py <= h) {
        ctx.save();
        ctx.strokeStyle = this.position.qty > 0 ? '#22d3ee' : '#fb923c';
        ctx.lineWidth = 1.8;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(0, py);
        ctx.lineTo(rightX, py);
        ctx.stroke();
        ctx.restore();
        const txt = `AVG ${this.position.qty > 0 ? '+' : ''}${this.position.qty} @ ${Number(this.position.avg_cost).toFixed(this.decimals)}`;
        ctx.font = '700 10px ui-monospace, SFMono-Regular, monospace';
        const tw = ctx.measureText(txt).width + 10;
        ctx.fillStyle = this.position.qty > 0 ? '#0e7490' : '#c2410c';
        ctx.fillRect(10, py - 9, tw, 17);
        ctx.fillStyle = '#fff';
        ctx.fillText(txt, 15, py + 3);
      }
    }

    // Preview & working order lines
    ctx.font = '700 10px ui-monospace, SFMono-Regular, monospace';
    for (const hdl of this._handles()) {
      const isDragging = this.dragState && this.dragState.kind === hdl.kind &&
        ((hdl.kind === 'preview' && this.dragState.field === hdl.field) ||
         (hdl.kind === 'order' && this.dragState.origPrice === hdl.price));
      const drawPx = isDragging ? this.dragState.curPrice : hdl.price;
      const py = this.priceToY(drawPx);
      if (py == null || py < -10 || py > h + 10) continue;
      ctx.save();
      ctx.strokeStyle = hdl.color;
      ctx.lineWidth = isDragging ? 2.4 : 1.5;
      if (hdl.kind === 'preview' || isDragging) ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(rightX, py);
      ctx.stroke();
      ctx.restore();

      const lbl = `↕ ${hdl.label} @ ${Number(drawPx).toFixed(this.decimals)}`;
      const tw = ctx.measureText(lbl).width + 12;
      const lx = Math.max(10, rightX - tw - 8);
      ctx.fillStyle = hdl.kind === 'preview' ? 'rgba(6, 9, 18, 0.94)' : hdl.color;
      ctx.fillRect(lx, py - 9, tw, 17);
      if (hdl.kind === 'preview') {
        ctx.strokeStyle = hdl.color;
        ctx.lineWidth = 1.2;
        ctx.strokeRect(lx, py - 9, tw, 17);
        ctx.fillStyle = hdl.color;
      } else {
        ctx.fillStyle = '#060912';
      }
      ctx.fillText(lbl, lx + 6, py + 3);
    }

    // Click-to-Anchor VWAP crosshair banner
    if (this.pickingAvwap && this.hoverX != null) {
      const bar = this._barAtX(this.hoverX);
      ctx.save();
      ctx.strokeStyle = '#e879f9';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(this.hoverX, 0);
      ctx.lineTo(this.hoverX, h);
      ctx.stroke();
      ctx.restore();
      const dStr = bar ? new Date(bar.time * 1000).toISOString().slice(0, 16).replace('T', ' ') : '';
      const txt = `📌 CLICK TO ANCHOR VWAP @ ${dStr} UTC [Esc to cancel]`;
      const tw = ctx.measureText(txt).width + 14;
      const tx = Math.max(10, Math.min(rightX - tw - 10, this.hoverX - tw * 0.5));
      ctx.fillStyle = '#701a75';
      ctx.fillRect(tx, 52, tw, 20);
      ctx.fillStyle = '#fff';
      ctx.fillText(txt, tx + 7, 66);
    }

    // Click-Stop picking banner with live equalized-risk Qty projection
    if (this.pickingStopSide && this.hoverY != null && this.hoverPrice != null) {
      const isBuy = this.pickingStopSide === 'BUY';
      const refEntry = this.cb.getRefEntry ? this.cb.getRefEntry(this.pickingStopSide) : 0;
      const isInvalid = refEntry > 0 && ((isBuy && this.hoverPrice >= refEntry) || (!isBuy && this.hoverPrice <= refEntry));
      ctx.save();
      ctx.strokeStyle = isInvalid ? '#f59e0b' : '#ef4444';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(0, this.hoverY);
      ctx.lineTo(rightX, this.hoverY);
      ctx.stroke();
      ctx.restore();

      let txt;
      if (isInvalid) {
        txt = `⚠ ${this.pickingStopSide} SL MUST BE ${isBuy ? 'BELOW' : 'ABOVE'} ${refEntry.toFixed(this.decimals)}`;
      } else {
        const proj = this.cb.projectStop ? this.cb.projectStop(this.pickingStopSide, this.hoverPrice) : null;
        txt = proj
          ? `🎯 SET SL @ ${this.hoverPrice.toFixed(this.decimals)} · Qty: ${proj.qty}${proj.capped ? ' (cap)' : ''} · -$${proj.risk.toFixed(0)} · $${Math.round(proj.notional).toLocaleString()}`
          : `🎯 CLICK TO SET SL @ ${this.hoverPrice.toFixed(this.decimals)}`;
      }
      const tw = ctx.measureText(txt).width + 14;
      const tx = Math.max(10, Math.min(rightX - tw - 10, Math.floor((rightX - tw) * 0.5)));
      const ty = Math.max(36, this.hoverY - 22);
      ctx.fillStyle = isInvalid ? '#92400e' : '#991b1b';
      ctx.fillRect(tx, ty, tw, 19);
      ctx.fillStyle = '#fff';
      ctx.fillText(txt, tx + 7, ty + 13);
    }
  }

  _rafLoop() {
    if (this.useFallback) this._drawFallback();
    this._drawOverlay();
    requestAnimationFrame(() => this._rafLoop());
  }
}
