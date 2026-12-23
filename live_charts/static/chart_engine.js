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
    this.pineSeriesMap = new Map(); // id -> { series, meta }

    this.symbol = '';
    this.tf = '5m';
    this.bars = [];
    this.overlays = {};
    this.levels = {};
    this.pine = {};
    this.pineGapBoxes = [];
    this.pineMarkers = [];
    this.owlVolByTime = new Map();
    this._orders = [];
    this._position = null;
    this._preview = null;
    this.minTick = 0.01;
    this.decimals = 2;
    this.multiplier = 1.0;

    this.showVwap = true;
    this.showLevels = true;
    this.showOwlVolume = true;
    this.showBidAsk = true;
    this.showMoralesLevels = true;
    this.reentryBanner = null;

    this.macdEnabled = false;
    this.macdParams = { fast: 12, slow: 26, signal: 9, tag: '' };
    this.macdEls = null;
    this.macdChart = null;
    this.macdHistSeries = null;
    this.macdLineSeries = null;
    this.macdSigSeries = null;
    this.macdZeroLine = null;
    this._macdLatest = null;
    this._macdByTime = new Map();
    this._syncingLogicalRange = false;
    this._syncingCrosshair = false;

    this._pickingStopSide = null; // 'BUY' | 'SELL' | null
    this._pickingAvwap = false;
    this.dragState = null; // { kind: 'order'|'preview', field, orders, price }
    this.hoverX = null;
    this.hoverY = null;
    this.hoverPrice = null;

    this.width = 800;
    this.height = 500;
    this.priceLines = [];
    this.bidLine = null;
    this.askLine = null;
    this.extPriceLine = null;
    this._fallbackRange = { min: 0, max: 100 };

    this._dirty = true;
    this._rafId = 0;
    this._sizedOnce = false;
    this._boundDraw = () => {
      this._rafId = 0;
      if (document.hidden || !this._dirty) return;
      this._dirty = false;
      if (this.useFallback) this._drawFallback();
      this._drawOverlay();
    };
    this._boundVis = () => {
      if (!document.hidden) this.resize();
    };
    document.addEventListener('visibilitychange', this._boundVis);

    this._initEngine();
    this._bindEvents();
    this.resize();
    if (typeof ResizeObserver === 'function') {
      const target = this.container.parentElement || this.container;
      this._resizeObserver = new ResizeObserver(() => this.resize());
      this._resizeObserver.observe(target);
    }
    requestAnimationFrame(() => this.resize());
    this.markDirty();
  }

  get orders() { return this._orders; }
  set orders(v) { this._orders = v || []; this.markDirty(); }

  get position() { return this._position; }
  set position(v) { this._position = v || null; this.markDirty(); }

  get preview() { return this._preview; }
  set preview(v) { this._preview = v || null; this.markDirty(); }

  get pickingStopSide() { return this._pickingStopSide; }
  set pickingStopSide(v) { this._pickingStopSide = v || null; this.markDirty(); }

  get pickingAvwap() { return this._pickingAvwap; }
  set pickingAvwap(v) { this._pickingAvwap = Boolean(v); this.markDirty(); }

  markDirty() {
    this._dirty = true;
    if (document.hidden || this._rafId) return;
    this._rafId = requestAnimationFrame(this._boundDraw);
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
          rightPriceScale: { borderColor: 'rgba(148, 163, 184, 0.25)', minimumWidth: 78, scaleMargins: { top: 0.08, bottom: 0.22 } },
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
          if (this.macdEnabled && this.macdChart && this.macdLineSeries && !this._syncingCrosshair) {
            this._syncingCrosshair = true;
            try {
              if (param && param.time != null) {
                const hv = this._macdByTime ? this._macdByTime.get(Number(param.time)) : null;
                const val = (hv && hv.macd != null && Number.isFinite(hv.macd)) ? hv.macd : 0;
                this._renderMacdHud(hv || this._macdLatest);
                this.macdChart.setCrosshairPosition(val, param.time, this.macdLineSeries);
              } else {
                this._renderMacdHud(this._macdLatest);
                this.macdChart.clearCrosshairPosition();
              }
            } catch { /* ignore */ }
            this._syncingCrosshair = false;
          }
          if (this.pickingStopSide || this.pickingAvwap || this.dragState || this.useFallback) {
            this.markDirty();
          }
        });
        this.chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
          this.markDirty();
          if (range && this.macdChart && this.macdEnabled && !this._syncingLogicalRange) {
            this._syncingLogicalRange = true;
            try { this.macdChart.timeScale().setVisibleLogicalRange(range); } catch { /* ignore */ }
            this._syncingLogicalRange = false;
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
    const parent = this.container.parentElement;
    const pRect = parent ? parent.getBoundingClientRect() : null;
    const cRect = this.container.getBoundingClientRect();
    const rawW = Math.max(cRect.width || 0, pRect ? (pRect.width || 0) : 0);
    const rawH = Math.max(cRect.height || 0, pRect ? (pRect.height || 0) : 0);
    if (rawW < 50 || rawH < 50) return;

    const w = Math.floor(rawW);
    const h = Math.floor(rawH);
    if (this._sizedOnce && w === this.width && h === this.height) {
      this.markDirty();
      return;
    }
    this._sizedOnce = true;
    this.width = w;
    this.height = h;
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
    if (this.macdChart && this.macdEnabled && this.macdEls && this.macdEls.container) {
      const mRect = this.macdEls.container.getBoundingClientRect();
      if (mRect.width >= 50 && mRect.height >= 40) {
        this.macdChart.applyOptions({ width: Math.floor(mRect.width), height: Math.floor(mRect.height) });
      }
    }
    this.markDirty();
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
    if (this.extPriceLine) {
      try { this.candleSeries.removePriceLine(this.extPriceLine); } catch { /* ignore */ }
      this.extPriceLine = null;
    }
  }

  updateExtPriceLine(price, prevClose = 0, sessionTag = 'PRE') {
    if (!this.candleSeries) return;
    const isDaily = this.tf === '1D' || this.tf === '1W';
    const px = Number(price || 0);
    const pc = Number(prevClose || 0) || (this.bars.length ? Number(this.bars[this.bars.length - 1].close || 0) : 0);
    const sane = px > 0 && (pc <= 0 || (px >= pc * 0.2 && px <= pc * 5.0));
    if (!isDaily || !sane) {
      if (this.extPriceLine) {
        try { this.candleSeries.removePriceLine(this.extPriceLine); } catch { /* ignore */ }
        this.extPriceLine = null;
      }
      return;
    }
    const chgPct = pc > 0 ? ((px - pc) / pc) * 100 : 0;
    const sign = chgPct >= 0 ? '+' : '';
    const title = pc > 0 ? `${sessionTag} ${sign}${chgPct.toFixed(2)}%` : `${sessionTag}`;
    const color = px >= pc ? '#22d3ee' : '#fb7185';
    if (!this.extPriceLine) {
      this.extPriceLine = this.candleSeries.createPriceLine({
        price: px,
        color,
        lineWidth: 1.5,
        lineStyle: 2,
        axisLabelVisible: true,
        title,
      });
    } else {
      this.extPriceLine.applyOptions({ price: px, color, title });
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
    this.markDirty();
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

  getActiveLegendMeta() {
    const maList = Object.values(this.overlays.mas || {}).map((m) => ({
      id: m.id, label: m.label, color: m.color,
    }));
    const avList = (this.overlays.avwaps || []).map((a) => ({
      id: a.id, label: a.label, color: a.color, anchor_ts: a.anchor_ts,
    }));
    const pineList = (this.pine && this.pine.lines || []).map((p) => ({
      id: p.id, label: p.label, color: p.color,
    }));
    return { mas: maList, avwaps: avList, pineLines: pineList };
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
    const pineLines = {};
    for (const entry of (this.pine && this.pine.lines) || []) {
      pineLines[entry.id] = last(entry.points);
    }
    return { mas, avwaps, pineLines, vwap: last(this.overlays.vwap) };
  }

  setData(payload) {
    if (this.height <= 220 && ((this.container.parentElement && this.container.parentElement.clientHeight) || 0) > 240) {
      this.resize();
    }
    const prevSym = this.symbol;
    this.symbol = payload.symbol || this.symbol;
    this.tf = payload.tf || this.tf;
    this.bars = payload.bars || [];
    this.overlays = payload.overlays || {};
    this.levels = payload.levels || {};
    this.pine = payload.pine || {};
    this.pineGapBoxes = Array.isArray(this.pine.gap_boxes) ? this.pine.gap_boxes : [];
    this.pineMarkers = Array.isArray(this.pine.markers) ? this.pine.markers : [];
    const spec = payload.instrument || {};
    this.minTick = spec.min_tick || 0.01;
    this.decimals = spec.price_decimals != null ? spec.price_decimals : 2;
    this.multiplier = Number(spec.multiplier || 1.0);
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
        this._clearDynamicSeries(this.pineSeriesMap);
        try { this.candleSeries.setMarkers([]); } catch { /* ignore */ }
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
      if (this.macdEnabled) this._renderMacdData();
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

    // Per-symbol Pine Script indicator lines (620 EMA6/20, BB EMA12/50)
    const pineLines = (this.pine && Array.isArray(this.pine.lines)) ? this.pine.lines : [];
    const keepPine = new Set(pineLines.map((p) => p.id));
    for (const [id, entry] of [...this.pineSeriesMap.entries()]) {
      if (!keepPine.has(id)) {
        try { this.chart.removeSeries(entry.series); } catch { /* ignore */ }
        this.pineSeriesMap.delete(id);
      }
    }
    for (const p of pineLines) {
      let entry = this.pineSeriesMap.get(p.id);
      if (!entry) {
        const ser = this.chart.addLineSeries({
          color: p.color || '#22c55e',
          lineWidth: 1.5,
          lineStyle: p.id.startsWith('p620_') ? 0 : 2,
          priceLineVisible: false,
          lastValueVisible: false,
        });
        entry = { series: ser, meta: p };
        this.pineSeriesMap.set(p.id, entry);
      } else {
        entry.series.applyOptions({ color: p.color || '#22c55e' });
        entry.meta = p;
      }
      entry.series.setData(p.points || []);
    }

    // Pine Script chart markers (must be sorted strictly ascending by time for Lightweight Charts 4.1)
    if (this.candleSeries) {
      const sortedMarkers = (this.pineMarkers || [])
        .filter((m) => m && m.time != null)
        .map((m) => ({
          time: Number(m.time),
          position: m.position || 'belowBar',
          color: m.color || '#38bdf8',
          shape: m.shape || 'arrowUp',
          text: String(m.text || ''),
        }))
        .sort((a, b) => a.time - b.time);
      try {
        this.candleSeries.setMarkers(sortedMarkers);
      } catch {
        try { this.candleSeries.setMarkers([]); } catch { /* ignore */ }
      }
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
      D10_SMA: '#38bdf8',
      D20_EMA: '#f59e0b',
      D50_SMA: '#a855f7',
      D6_EMA: '#ec4899',
      UR_LOW: '#22c55e',
      SUP_GAP: '#10b981',
      RES_GAP: '#ef4444',
      SWING_20E_VIOL: '#fb7185',
      BGU_LOW: '#06b6d4',
      DTSS_PEAK: '#f97316',
      CENTURY_MARK: '#eab308',
      W9_EMA: '#c084fc',
      ATH_AVWAP: '#2dd4bf',
    };
    const titleMap = {
      D6_EMA: '1D 6-EMA',
      D10_SMA: '1D 10-DMA',
      D20_EMA: '1D 20-DEMA',
      D50_SMA: '1D 50-DMA',
      UR_LOW: '1D U&R Low',
      SUP_GAP: '1D Sup Gap',
      RES_GAP: '1D Res Gap',
      SWING_20E_VIOL: '20E 2-Step Stop',
      BGU_LOW: 'BGU/GUPP Low',
      DTSS_PEAK: 'DTSS Peak',
      CENTURY_MARK: 'Century $',
      W9_EMA: 'W9 EMA',
      ATH_AVWAP: 'ATH AVWAP',
    };
    const moralesKeys = new Set([
      'D6_EMA', 'D10_SMA', 'D20_EMA', 'D50_SMA', 'UR_LOW', 'SUP_GAP', 'RES_GAP',
      'SWING_20E_VIOL', 'BGU_LOW', 'DTSS_PEAK', 'CENTURY_MARK', 'W9_EMA', 'ATH_AVWAP',
    ]);
    for (const [name, pxRaw] of Object.entries(this.levels || {})) {
      if (moralesKeys.has(name) && !this.showMoralesLevels) continue;
      const px = Number(pxRaw);
      if (!px || !colors[name]) continue;
      if (ref > 0 && (px < ref * 0.2 || px > ref * 5.0)) continue;
      const style = name === 'PDC' ? 1 : ((name === 'SUP_GAP' || name === 'RES_GAP' || name === 'W9_EMA') ? 3 : 2);
      const thick = name === 'D20_EMA' || name === 'UR_LOW' || name === 'SWING_20E_VIOL' || name === 'BGU_LOW' || name === 'DTSS_PEAK';
      const pl = this.candleSeries.createPriceLine({
        price: px,
        color: colors[name],
        lineWidth: thick ? 1.5 : 1,
        lineStyle: style,
        axisLabelVisible: true,
        title: titleMap[name] || name,
      });
      this.priceLines.push(pl);
    }
  }

  setOverlayFlags({ vwap, levels, owlVolume, bidAsk, moralesLevels }) {
    if (vwap !== undefined) this.showVwap = Boolean(vwap);
    if (levels !== undefined) this.showLevels = Boolean(levels);
    if (owlVolume !== undefined) this.showOwlVolume = Boolean(owlVolume);
    if (moralesLevels !== undefined) this.showMoralesLevels = Boolean(moralesLevels);
    if (bidAsk !== undefined) {
      this.showBidAsk = Boolean(bidAsk);
      if (!this.showBidAsk) this._clearQuoteLines();
    }
    this._applyVolumeData();
    this._applyOverlays();
    this._applyLevelPriceLines();
    this.markDirty();
  }

  setReentryBanner(state) {
    this.reentryBanner = state && state.armed ? state : null;
    this.markDirty();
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
    if (this.macdEnabled) this._renderMacdData();
    this.markDirty();
  }

  attachMacdPane(els) {
    this.macdEls = els || null;
    if (this.macdEnabled) this.setMacdConfig({ enabled: true, ...this.macdParams });
  }

  _ensureMacdChart() {
    if (this.macdChart || !this.macdEls || !this.macdEls.container) return Boolean(this.macdChart);
    if (!(window.LightweightCharts && typeof window.LightweightCharts.createChart === 'function')) return false;
    try {
      const mRect = this.macdEls.container.getBoundingClientRect();
      this.macdChart = window.LightweightCharts.createChart(this.macdEls.container, {
        width: Math.max(200, Math.floor(mRect.width || this.width || 600)),
        height: Math.max(80, Math.floor(mRect.height || 150)),
        layout: { background: { color: '#060912' }, textColor: '#cbd5e1', fontSize: 10 },
        grid: {
          vertLines: { color: 'rgba(148, 163, 184, 0.05)' },
          horzLines: { color: 'rgba(148, 163, 184, 0.07)' },
        },
        crosshair: { mode: 0 },
        rightPriceScale: { borderColor: 'rgba(148, 163, 184, 0.25)', minimumWidth: 78, scaleMargins: { top: 0.22, bottom: 0.10 } },
        timeScale: { borderColor: 'rgba(148, 163, 184, 0.25)', timeVisible: true, secondsVisible: false },
      });
      this.macdHistSeries = this.macdChart.addHistogramSeries({
        priceLineVisible: false,
        lastValueVisible: false,
      });
      this.macdZeroLine = this.macdHistSeries.createPriceLine({
        price: 0,
        color: 'rgba(148, 163, 184, 0.45)',
        lineWidth: 1,
        lineStyle: 2,
        axisLabelVisible: false,
        title: '',
      });
      this.macdLineSeries = this.macdChart.addLineSeries({
        color: '#2962FF',
        lineWidth: 1.5,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      this.macdSigSeries = this.macdChart.addLineSeries({
        color: '#FF6D00',
        lineWidth: 1.5,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      this.macdChart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
        if (range && this.chart && this.macdEnabled && !this._syncingLogicalRange) {
          this._syncingLogicalRange = true;
          try { this.chart.timeScale().setVisibleLogicalRange(range); } catch { /* ignore */ }
          this._syncingLogicalRange = false;
        }
      });
      this.macdChart.subscribeCrosshairMove((param) => {
        if (!param || param.time == null) {
          this._renderMacdHud(this._macdLatest);
          if (this.chart && !this._syncingCrosshair) {
            this._syncingCrosshair = true;
            try { this.chart.clearCrosshairPosition(); } catch { /* ignore */ }
            this._syncingCrosshair = false;
          }
          return;
        }
        const tNum = Number(param.time);
        const hv = this._macdByTime ? this._macdByTime.get(tNum) : null;
        this._renderMacdHud(hv || this._macdLatest);
        if (this.chart && this.candleSeries && !this._syncingCrosshair) {
          this._syncingCrosshair = true;
          try {
            const bar = this.bars.find((b) => Number(b.time) === tNum);
            if (bar) {
              this.chart.setCrosshairPosition(Number(bar.close), param.time, this.candleSeries);
              if (this.cb.onHoverBar) this.cb.onHoverBar(bar, null);
            }
          } catch { /* ignore */ }
          this._syncingCrosshair = false;
        }
      });
      return true;
    } catch {
      this.macdChart = null;
      return false;
    }
  }

  _emaValues(values, period) {
    const p = Math.max(2, Math.round(Number(period) || 12));
    const out = new Array(values.length).fill(null);
    if (values.length < p) return out;
    let sum = 0;
    for (let i = 0; i < p; i++) sum += values[i];
    let prev = sum / p;
    out[p - 1] = prev;
    const k = 2 / (p + 1);
    for (let i = p; i < values.length; i++) {
      prev = values[i] * k + prev * (1 - k);
      out[i] = prev;
    }
    return out;
  }

  _computeMacdSeries(bars, fast, slow, signal) {
    const histData = [];
    const macdData = [];
    const sigData = [];
    const byTime = new Map();
    if (!bars || bars.length < Math.max(fast, slow) + 2) {
      return { histData, macdData, sigData, byTime, latest: null };
    }
    const closes = bars.map((b) => Number(b.close));
    const emaFast = this._emaValues(closes, fast);
    const emaSlow = this._emaValues(closes, slow);
    const macdLine = closes.map((_, i) => (
      emaFast[i] != null && emaSlow[i] != null ? emaFast[i] - emaSlow[i] : 0
    ));
    const sigLine = this._emaValues(macdLine, signal);
    let prevHist = 0;
    for (let i = 0; i < bars.length; i++) {
      const t = Number(bars[i].time);
      if (emaFast[i] == null || emaSlow[i] == null) {
        // Keep 1:1 logical bar index parity with main candlestick chart via whitespace points
        histData.push({ time: t });
        macdData.push({ time: t });
        sigData.push({ time: t });
        continue;
      }
      const m = macdLine[i];
      const s = sigLine[i] != null ? sigLine[i] : 0;
      const h = m - s;
      let color = '#26A69A';
      if (h >= 0) color = h >= prevHist ? '#26A69A' : '#B2DFDB';
      else color = h <= prevHist ? '#FF5252' : '#FFCDD2';
      histData.push({ time: t, value: h, color });
      macdData.push({ time: t, value: m });
      if (sigLine[i] != null) sigData.push({ time: t, value: s });
      else sigData.push({ time: t });
      byTime.set(t, { macd: m, signal: sigLine[i] != null ? s : null, hist: h, color });
      prevHist = h;
    }
    let lastKey = null;
    for (let i = histData.length - 1; i >= 0; i--) {
      if (histData[i].value != null) { lastKey = histData[i].time; break; }
    }
    return { histData, macdData, sigData, byTime, latest: lastKey != null ? byTime.get(lastKey) : null };
  }

  _renderMacdHud(vals) {
    if (!this.macdEls) return;
    const { fast, slow, signal, tag } = this.macdParams;
    if (this.macdEls.titleEl) {
      this.macdEls.titleEl.textContent = `MACD (${fast}, ${slow}, ${signal})${tag ? ` · ${tag}` : ''}`;
    }
    if (!this.macdEls.valsEl) return;
    if (!vals) {
      this.macdEls.valsEl.innerHTML = '<span style="color:var(--text-muted)">—</span>';
      return;
    }
    const dec = Math.max(2, Math.min(4, this.decimals));
    const fmt = (v) => (v != null && Number.isFinite(v) ? Number(v).toFixed(dec) : '—');
    this.macdEls.valsEl.innerHTML = [
      `<span style="color:${vals.color || '#cbd5e1'}">Hist <b>${fmt(vals.hist)}</b></span>`,
      `<span style="color:#60a5fa">MACD <b>${fmt(vals.macd)}</b></span>`,
      `<span style="color:#fb923c">Sig <b>${fmt(vals.signal)}</b></span>`,
    ].join('');
  }

  _renderMacdData() {
    if (!this.macdEnabled || !this._ensureMacdChart()) return;
    const { fast, slow, signal } = this.macdParams;
    const res = this._computeMacdSeries(this.bars, fast, slow, signal);
    this._macdByTime = res.byTime;
    this._macdLatest = res.latest;
    this.macdHistSeries.setData(res.histData);
    this.macdLineSeries.setData(res.macdData);
    this.macdSigSeries.setData(res.sigData);
    this._renderMacdHud(res.latest);
    if (this.chart && this.macdChart && !this._syncingLogicalRange) {
      const r = this.chart.timeScale().getVisibleLogicalRange();
      if (r) {
        this._syncingLogicalRange = true;
        try { this.macdChart.timeScale().setVisibleLogicalRange(r); } catch { /* ignore */ }
        this._syncingLogicalRange = false;
      }
    }
  }

  setMacdConfig({ enabled, fast = 12, slow = 26, signal = 9, tag = '' } = {}) {
    const f = Math.max(2, Math.min(100, Math.round(Number(fast) || 12)));
    const s = Math.max(f + 1, Math.min(200, Math.round(Number(slow) || 26)));
    const g = Math.max(2, Math.min(100, Math.round(Number(signal) || 9)));
    this.macdEnabled = Boolean(enabled);
    this.macdParams = { fast: f, slow: s, signal: g, tag: tag || '' };
    if (this.macdEls && this.macdEls.wrap) {
      this.macdEls.wrap.classList.toggle('hidden', !this.macdEnabled);
    }
    if (this.chart) {
      try { this.chart.timeScale().applyOptions({ visible: !this.macdEnabled }); } catch { /* ignore */ }
    }
    if (this.macdEnabled) {
      requestAnimationFrame(() => {
        this.resize();
        this._renderMacdData();
        // Force final 1:1 logical alignment after layout completes
        requestAnimationFrame(() => {
          if (this.chart && this.macdChart && this.macdEnabled) {
            const r = this.chart.timeScale().getVisibleLogicalRange();
            if (r) {
              this._syncingLogicalRange = true;
              try { this.macdChart.timeScale().setVisibleLogicalRange(r); } catch { /* ignore */ }
              this._syncingLogicalRange = false;
            }
          }
        });
      });
    } else {
      requestAnimationFrame(() => this.resize());
    }
  }

  setInteractiveMode(active) {
    this.overlay.style.pointerEvents = active ? 'auto' : 'none';
    this.markDirty();
  }

  _fmtSignedUsd(val) {
    const n = Number(val || 0);
    return `${n >= 0 ? '+' : '-'}$${Math.abs(n).toFixed(2)}`;
  }

  _calcOrderPnl(orders, px) {
    if (!orders || !orders.length || !(px > 0)) return null;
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
      const entry = (first.parent_id && this.orders.find((x) => x.order_id === first.parent_id))
        || this.orders.find((x) => String(x.role || '').toUpperCase() === 'ENTRY');
      if (!entry) return null;
      ref = Number(entry.limit_price || entry.stop_price || 0);
      dir = entry.action === 'BUY' ? 1 : -1;
    }
    if (!(ref > 0) || !dir) return null;
    const qty = orders.reduce((s, o) => s + Number(o.qty || 0), 0);
    const pnl = (Number(px) - ref) * dir * qty * Number(this.multiplier || 1.0);
    return { pnl, text: this._fmtSignedUsd(pnl) };
  }

  _typeBadge(otype, action) {
    const ot = String(otype || 'LMT').toUpperCase();
    if (ot === 'MKT') return action === 'BUY' ? 'MKT (Lift)' : 'MKT (Hit)';
    return ot;
  }

  _handles() {
    const list = [];
    const p = this.preview;
    if (p) {
      if (p.entry_price != null) {
        const isMkt = p.order_type === 'MKT';
        list.push({
          kind: 'preview',
          field: 'entry_price',
          label: `PRE ${p.action} ${p.qty} ${this._typeBadge(p.order_type, p.action)}`,
          price: p.entry_price,
          color: p.action === 'BUY' ? '#38bdf8' : '#fb923c',
          draggable: !isMkt,
          approx: isMkt,
        });
      }
      if (p.attach_bracket && p.stop_price != null) {
        list.push({ kind: 'preview', field: 'stop_price', label: `PRE SL STP`, price: p.stop_price, color: '#ef4444', draggable: true });
      }
      if (p.attach_bracket && p.tp1_price != null) {
        list.push({ kind: 'preview', field: 'tp1_price', label: p.split ? 'PRE TP1 LMT' : 'PRE TP LMT', price: p.tp1_price, color: '#22c55e', draggable: true });
      }
      if (p.attach_bracket && p.split && p.tp2_price != null) {
        list.push({ kind: 'preview', field: 'tp2_price', label: 'PRE TP2 LMT', price: p.tp2_price, color: '#10b981', draggable: true });
      }
    }
    // Group working orders at same rounded price
    const groups = new Map();
    for (const o of this.orders || []) {
      const opx = o.order_type === 'STP' ? o.stop_price : (o.limit_price || o.stop_price);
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
      list.push({ kind: 'order', orders: g.orders, label: `${tag} ${first.action} ${qty} ${this._typeBadge(first.order_type, first.action)}`, price: g.price, color, draggable: true });
    }
    return list;
  }

  _priceScaleLeftX() {
    let scaleW = 72;
    if (this.chart && typeof this.chart.priceScale === 'function') {
      try {
        const w = Number(this.chart.priceScale('right').width());
        if (Number.isFinite(w) && w > 24) scaleW = w;
      } catch { /* fallback */ }
    }
    return Math.max(0, this.width - scaleW);
  }

  _hitHandle(x, y) {
    if (x >= this._priceScaleLeftX()) return null;
    for (const h of this._handles()) {
      if (h.draggable === false) continue;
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
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      if (x >= this._priceScaleLeftX()) return;
      const px = this.yToPrice(y);
      if (px != null && this.cb.onStopPicked) {
        e.preventDefault();
        e.stopPropagation();
        this.cb.onStopPicked(this.pickingStopSide || 'BUY', px);
      }
    }, true);

    this.container.parentElement.addEventListener('wheel', () => this.markDirty(), { passive: true });
    this.container.parentElement.addEventListener('pointermove', (e) => {
      const rect = this.overlay.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const onScale = x >= this._priceScaleLeftX();
      if (this.pickingStopSide || this.pickingAvwap || this.dragState) {
        this.hoverX = x;
        this.hoverY = y;
        this.hoverPrice = this.yToPrice(y);
        this.markDirty();
      } else {
        this.hoverX = null;
        this.hoverY = null;
        this.hoverPrice = null;
      }
      // Keep overlay click-through over the right price scale so native Y-axis drag scaling always wins
      if (onScale && !this.dragState) {
        this.setInteractiveMode(false);
        this.overlay.style.cursor = 'ns-resize';
        return;
      }
      // Enable overlay pointer capture when hovering near a draggable handle on the chart plot
      const hit = this._hitHandle(x, y);
      this.setInteractiveMode(Boolean(this.pickingStopSide || this.pickingAvwap || this.dragState || hit));
      this.overlay.style.cursor = (this.pickingStopSide || this.pickingAvwap) ? 'crosshair' : (hit || this.dragState ? 'ns-resize' : 'default');
    });

    this.overlay.addEventListener('pointerdown', (e) => {
      const rect = this.overlay.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      if (x >= this._priceScaleLeftX()) {
        this.setInteractiveMode(false);
        return;
      }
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
      const hit = this._hitHandle(x, y);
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
      this.markDirty();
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
    const rightX = Math.min(w - 68, this._priceScaleLeftX() - 4);

    // Drendel 3-state Gap Zones (from UC_MA_GAP.pine)
    if (this.pineGapBoxes && this.pineGapBoxes.length && this.bars.length) {
      ctx.save();
      ctx.font = '700 9px ui-monospace, SFMono-Regular, monospace';
      for (const g of this.pineGapBoxes) {
        const yTop = this.priceToY(Number(g.top));
        const yBot = this.priceToY(Number(g.bottom));
        if (yTop == null || yBot == null) continue;
        const rectY = Math.min(yTop, yBot);
        const rectH = Math.abs(yBot - yTop);
        if (rectY > h || rectY + rectH < 0 || rectH < 1) continue;
        let xStart = 0;
        if (this.chart && g.start_time) {
          const xc = this.chart.timeScale().timeToCoordinate(Number(g.start_time));
          if (xc != null) xStart = Math.max(0, Math.min(rightX - 10, xc));
        }
        const rectW = Math.max(8, rightX - xStart);
        let fill = 'rgba(148, 163, 184, 0.14)';
        let stroke = 'rgba(148, 163, 184, 0.50)';
        let tag = 'UNT';
        if (g.state === 'support') {
          fill = 'rgba(34, 197, 94, 0.14)';
          stroke = 'rgba(34, 197, 94, 0.55)';
          tag = 'SUP';
        } else if (g.state === 'resistance') {
          fill = 'rgba(239, 68, 68, 0.13)';
          stroke = 'rgba(239, 68, 68, 0.55)';
          tag = 'RES';
        }
        ctx.fillStyle = fill;
        ctx.fillRect(xStart, rectY, rectW, rectH);
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1;
        ctx.strokeRect(xStart, rectY, rectW, rectH);
        if (rectH >= 11 && rectW >= 54) {
          const gLbl = `${tag} ${g.direction === 'up' ? '+' : '-'}${Number(g.gap_pct || 0).toFixed(1)}%`;
          ctx.fillStyle = stroke;
          ctx.fillText(gLbl, rightX - ctx.measureText(gLbl).width - 6, rectY + Math.min(rectH - 3, 10));
        }
      }
      ctx.restore();
    }

    // Morales Max-1 Re-Entry Armed overlay line
    if (this.reentryBanner && this.reentryBanner.armed && this.reentryBanner.price > 0) {
      const ry = this.priceToY(Number(this.reentryBanner.price));
      if (ry != null && ry >= 0 && ry <= h) {
        const isTrig = Boolean(this.reentryBanner.triggered);
        const col = isTrig ? '#22c55e' : '#fbbf24';
        ctx.save();
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([7, 4]);
        ctx.beginPath();
        ctx.moveTo(0, ry);
        ctx.lineTo(rightX, ry);
        ctx.stroke();
        ctx.restore();
        const txt = isTrig
          ? `↻ RE-ENTRY TRIGGERED (MACD 620+) @ ${Number(this.reentryBanner.price).toFixed(this.decimals)}`
          : `↻ MAX-1 RE-ENTRY ARMED @ ${Number(this.reentryBanner.price).toFixed(this.decimals)}`;
        ctx.font = '700 9.5px ui-monospace, SFMono-Regular, monospace';
        const tw = ctx.measureText(txt).width + 10;
        ctx.fillStyle = isTrig ? 'rgba(21, 128, 61, 0.92)' : 'rgba(146, 64, 14, 0.92)';
        ctx.fillRect(10, Math.max(4, ry - 9), tw, 17);
        ctx.fillStyle = '#fff';
        ctx.fillText(txt, 15, Math.max(16, ry + 3));
      }
    }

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
        const lastClose = this.bars.length ? Number(this.bars[this.bars.length - 1].close || 0) : 0;
        const mktPx = Number(this.position.market_price || 0) || lastClose;
        const upnl = mktPx > 0
          ? (mktPx - Number(this.position.avg_cost)) * Number(this.position.qty) * Number(this.multiplier || 1.0)
          : Number(this.position.unrealized_pnl || 0);
        const txt = `AVG ${this.position.qty > 0 ? '+' : ''}${this.position.qty} @ ${Number(this.position.avg_cost).toFixed(this.decimals)} · Open P&L: ${this._fmtSignedUsd(upnl)}`;
        ctx.font = '700 10px ui-monospace, SFMono-Regular, monospace';
        const tw = ctx.measureText(txt).width + 10;
        ctx.fillStyle = upnl > 0.005 ? '#15803d' : (upnl < -0.005 ? '#b91c1c' : (this.position.qty > 0 ? '#0e7490' : '#c2410c'));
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

      const glyph = hdl.draggable === false ? '•' : '↕';
      const pxFmt = `${hdl.approx ? '~' : ''}${Number(drawPx).toFixed(this.decimals)}`;
      let extra = '';
      if (hdl.kind === 'order') {
        const pnlInfo = this._calcOrderPnl(hdl.orders, Number(drawPx));
        if (pnlInfo) extra = ` · ${pnlInfo.text}`;
      } else if (hdl.kind === 'preview' && this.preview && this.preview.attach_bracket) {
        const p = this.preview;
        const refEntry = Number(p.entry_price || 0);
        if (hdl.field === 'stop_price') {
          extra = ` (${Math.abs(refEntry - drawPx).toFixed(this.decimals)} pts · -$${Number(p.risk || 0).toFixed(2)})`;
        } else if (hdl.field === 'tp1_price') {
          extra = ` (+${Math.abs(drawPx - refEntry).toFixed(this.decimals)} pts · +$${Number(p.reward1_dollars || 0).toFixed(2)})`;
        } else if (hdl.field === 'tp2_price') {
          extra = ` (+${Math.abs(drawPx - refEntry).toFixed(this.decimals)} pts · +$${Number(p.reward2_dollars || 0).toFixed(2)})`;
        }
      }
      const lbl = `${glyph} ${hdl.label} @ ${pxFmt}${extra}`;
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
    this.markDirty();
  }
}
