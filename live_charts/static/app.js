import { LiveChartEngine } from './chart_engine.js';

const el = (id) => document.getElementById(id);

let ws = null;
let watchlists = {};
let activeWatchlist = 'Weekend / Overnight';
let activeSymbol = 'NVDA';
let activeTf = '5m';
let currentSpec = { symbol: 'NVDA', min_tick: 0.01, multiplier: 1.0, price_decimals: 2, is_future: false };
let riskConfig = {
  max_order_qty: 1000,
  max_futures_qty: 20,
  max_micro_futures_qty: 100,
  max_notional_usd: 250000,
  fat_finger_equity_pct: 5.0,
  fat_finger_ticks: 40,
  override_fat_finger: false,
  default_stop_ticks: 12,
  default_equity_stop_ticks: 100,
  default_tif: 'DAY',
  allow_outside_rth: true,
  equity_overnight_routing: false,
};
let quotesMap = new Map();
let ordersMap = new Map();
let positionsMap = new Map();
let sortCol = 'symbol';
let sortAsc = true;
let liveArmed = false;
let preview = null;
let lastAssetIsFuture = null;
let loadSeq = 0;
let alertRules = [];
let alertEvents = [];
let unreadAlerts = 0;
let pulseTimer = null;
let streamPlan = {
  streamed_watchlists: ['Weekend / Overnight', 'Futures Core', 'US Leaders'],
  max_l1_lines: 60,
  active_symbols: [],
  overflow_symbols: [],
  total_unique: 0,
  streamed_count: 0,
  watchlist_summary: [],
};

function flashPulseDot() {
  const dot = el('livePulseDot');
  if (!dot) return;
  dot.classList.add('flash');
  clearTimeout(pulseTimer);
  pulseTimer = setTimeout(() => dot.classList.remove('flash'), 240);
}

function playAlertChime() {
  if (!el('alertSoundChk') || !el('alertSoundChk').checked) return;
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(880, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(1175, ctx.currentTime + 0.12);
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.25);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.26);
  } catch { /* ignore autoplay restrictions */ }
}

let indConfig = {
  ma_configs: [
    { id: 'ema_8', type: 'ema', period: 8, color: '#38bdf8', enabled: true },
    { id: 'ema_21', type: 'ema', period: 21, color: '#facc15', enabled: true },
    { id: 'sma_50', type: 'sma', period: 50, color: '#c084fc', enabled: true },
    { id: 'sma_200', type: 'sma', period: 200, color: '#f97316', enabled: true },
  ],
  show_vwap: true,
  show_levels: true,
  show_owl_volume: true,
  show_bid_ask: true,
};
let symAvwaps = [];

function renderHudLegend(vals) {
  const box = el('hudLegend');
  if (!box) return;
  const v = vals || chart.latestOverlayValues();
  const meta = chart.getActiveLegendMeta();
  const d = currentSpec.price_decimals ?? 2;
  const fmt = (n) => (n != null && !Number.isNaN(n) ? Number(n).toFixed(d) : '—');
  const html = [];
  for (const m of meta.mas || []) {
    const val = (v.mas && v.mas[m.id] != null) ? v.mas[m.id] : null;
    html.push(`<span class="leg-item"><span class="leg-dot" style="background:${m.color}"></span><span style="color:${m.color}">${m.label}</span> <span>${fmt(val)}</span></span>`);
  }
  if (el('vwapChk').checked && v.vwap != null) {
    html.push(`<span class="leg-item"><span class="leg-dot" style="background:#22d3ee"></span><span style="color:#22d3ee">VWAP</span> <span>${fmt(v.vwap)}</span></span>`);
  }
  for (const a of meta.avwaps || []) {
    const val = (v.avwaps && v.avwaps[a.id] != null) ? v.avwaps[a.id] : null;
    html.push(`<span class="leg-item"><span class="leg-dot" style="background:${a.color}"></span><span style="color:${a.color}">${a.label}</span> <span>${fmt(val)}</span><button type="button" class="leg-x" data-rm-av="${a.id}" title="Remove Anchored VWAP">×</button></span>`);
  }
  box.innerHTML = html.join('');
  box.querySelectorAll('button[data-rm-av]').forEach((b) => {
    b.addEventListener('click', (e) => {
      e.stopPropagation();
      removeAvwap(b.dataset.rmAv);
    });
  });
}

// Readable, dismissible, hover-pausable toast (optional click action)
function hideToast() {
  clearTimeout(showToast._timer);
  el('toast').className = 'toast';
}
function scheduleHide(ms) {
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(hideToast, ms);
}
function showToast(msg, kind = '', onClick = null) {
  const t = el('toast');
  t.innerHTML = '';
  const span = document.createElement('span');
  span.textContent = msg;
  if (onClick) {
    span.style.cursor = 'pointer';
    span.style.textDecoration = 'underline';
    span.addEventListener('click', () => {
      onClick();
      hideToast();
    });
  }
  const x = document.createElement('button');
  x.type = 'button';
  x.className = 'toast-close';
  x.textContent = '×';
  x.setAttribute('aria-label', 'Dismiss');
  x.addEventListener('click', hideToast);
  t.appendChild(span);
  t.appendChild(x);
  t.className = `toast show ${kind}`;
  showToast._kind = kind;
  scheduleHide(kind === 'err' ? 12000 : (kind === 'warn' ? 8000 : 4500));
}
el('toast').addEventListener('mouseenter', () => clearTimeout(showToast._timer));
el('toast').addEventListener('mouseleave', () => {
  if (!el('toast').classList.contains('show')) return;
  scheduleHide(showToast._kind === 'err' || showToast._kind === 'warn' ? 4000 : 1500);
});

async function apiGet(url) {
  const resp = await fetch(url);
  const data = await resp.json();
  if (!resp.ok || data.ok === false) {
    showToast(data.error || data.detail || `Error ${resp.status}`, 'err');
    return null;
  }
  return data;
}

async function apiPost(url, body = {}) {
  try {
    const resp = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await resp.json();
    if (!resp.ok || data.ok === false) {
      showToast(data.error || data.detail || `Error ${resp.status}`, 'err');
      return null;
    }
    return data;
  } catch (err) {
    showToast(String(err), 'err');
    return null;
  }
}

function getRefEntry(side) {
  const q = quotesMap.get(activeSymbol) || {};
  const offset = Number(el('offsetInput').value) || 0;
  const mt = currentSpec.min_tick || 0.01;
  const raw = side === 'BUY'
    ? ((q.ask || q.last || currentSpec.base_price || 100) + offset)
    : ((q.bid || q.last || currentSpec.base_price || 100) - offset);
  return Number((Math.round(raw / mt) * mt).toFixed(currentSpec.price_decimals ?? 2));
}

function computeDasSizing(entry, stop, split) {
  const mult = currentSpec.multiplier || 1.0;
  const dist = Math.max(currentSpec.min_tick || 0.01, Math.abs(entry - stop));
  const mode = el('sizingModeSelect').value;
  const riskUsd = Number(el('riskDollarsInput').value) || 250;
  const fixedQty = Math.max(1, Number(el('fixedQtyInput').value) || 1);
  let maxQ = currentSpec.is_micro_future
    ? (riskConfig.max_micro_futures_qty || 100)
    : (currentSpec.is_future ? (riskConfig.max_futures_qty || 20) : (riskConfig.max_order_qty || 1000));
  let capReason = 'max cap';
  if (!currentSpec.is_future && entry > 0 && riskConfig.max_notional_usd > 0) {
    const nCap = Math.max(1, Math.floor(riskConfig.max_notional_usd / (entry * mult)));
    if (nCap < maxQ) { maxQ = nCap; capReason = 'notional cap'; }
  }
  const perUnit = dist * mult;
  let qty = fixedQty;
  let capped = false;
  if (mode === 'risk') {
    const raw = Math.floor(riskUsd / perUnit);
    capped = raw > maxQ;
    qty = Math.max(split ? 2 : 1, Math.min(maxQ, raw));
  }
  return {
    qty,
    capped,
    capReason,
    perUnit,
    risk: dist * qty * mult,
    notional: qty * entry * mult,
    stopTicks: Math.round(dist / (currentSpec.min_tick || 0.01)),
  };
}

function recalcPreview(p) {
  if (!p) return;
  const mt = currentSpec.min_tick || 0.01;
  const dec = currentSpec.price_decimals ?? 2;
  const snap = (v) => Number((Math.round(Number(v) / mt) * mt).toFixed(dec));
  const isBuy = p.action === 'BUY';
  p.entry_price = snap(p.entry_price);
  if (p.attach_bracket) {
    const s = snap(p.stop_price);
    p.stop_price = isBuy ? Math.min(s, snap(p.entry_price - mt)) : Math.max(s, snap(p.entry_price + mt));
    const dist = Math.max(mt, Math.abs(p.entry_price - p.stop_price));
    if (!p.custom_tp1) p.tp1_price = snap(isBuy ? p.entry_price + dist : p.entry_price - dist);
    if (!p.custom_tp2) p.tp2_price = snap(isBuy ? p.entry_price + 2 * dist : p.entry_price - 2 * dist);
    p.tp1_price = isBuy ? Math.max(snap(p.tp1_price), snap(p.entry_price + mt)) : Math.min(snap(p.tp1_price), snap(p.entry_price - mt));
    p.tp2_price = isBuy ? Math.max(snap(p.tp2_price), snap(p.entry_price + mt)) : Math.min(snap(p.tp2_price), snap(p.entry_price - mt));
    const sz = computeDasSizing(p.entry_price, p.stop_price, p.split);
    Object.assign(p, { qty: sz.qty, capped: sz.capped, capReason: sz.capReason, perUnit: sz.perUnit, risk: sz.risk, notional: sz.notional, stopTicks: sz.stopTicks });
  } else {
    p.qty = Math.max(1, Number(el('fixedQtyInput').value) || 1);
    p.notional = p.qty * p.entry_price * (currentSpec.multiplier || 1);
    p.risk = 0;
  }

  chart.preview = p;
  el('previewCard').classList.remove('hidden');
  el('prevTitle').textContent = `${p.action} ${p.qty} ${activeSymbol}`;
  el('prevTitle').style.color = isBuy ? '#4ade80' : '#f87171';
  const tpRef = p.split ? p.tp2_price : p.tp1_price;
  const rr = (p.attach_bracket && Math.abs(p.entry_price - p.stop_price) > 0)
    ? (Math.abs(tpRef - p.entry_price) / Math.abs(p.entry_price - p.stop_price)).toFixed(2) : '—';
  el('prevRR').textContent = p.attach_bracket ? `R:R ${rr}` : 'NAKED';
  const rows = [
    ['Entry', p.entry_price.toFixed(dec)],
    ['Qty', `${p.qty}${p.capped ? ` (${p.capReason})` : ''}${p.perUnit ? ` ($${p.perUnit.toFixed(2)}/u)` : ''}`],
    ['Notional', `$${Math.round(p.notional).toLocaleString()}`],
  ];
  if (p.attach_bracket) {
    rows.push(['Stop-Loss', `${p.stop_price.toFixed(dec)} (${p.stopTicks}t · -$${p.risk.toFixed(0)})`]);
    rows.push([p.split ? 'TP1 / TP2' : 'TP', p.split ? `${p.tp1_price.toFixed(dec)} / ${p.tp2_price.toFixed(dec)}` : p.tp1_price.toFixed(dec)]);
  }
  el('prevRows').innerHTML = rows.map(([k, v]) => `<span style="color:var(--text-muted)">${k}</span><span style="text-align:right;font-weight:700">${v}</span>`).join('');
}

function clearPreview() {
  preview = null;
  chart.preview = null;
  chart.pickingStopSide = null;
  chart.setInteractiveMode(false);
  el('longPickBtn').classList.remove('btn-warn');
  el('shortPickBtn').classList.remove('btn-warn');
  el('previewCard').classList.add('hidden');
}

function openPreview(action, entryMode, customStop = null) {
  const isBuy = action === 'BUY';
  const entry = getRefEntry(action);
  const stopTks = Number(el('stopTicksInput').value) || (currentSpec.is_future ? 12 : 100);
  const mt = currentSpec.min_tick || 0.01;
  preview = {
    action,
    entry_mode: entryMode,
    order_type: entryMode === 'mkt' ? 'MKT' : 'LMT',
    entry_price: entry,
    stop_price: customStop != null ? customStop : (isBuy ? entry - stopTks * mt : entry + stopTks * mt),
    tp1_price: null,
    tp2_price: null,
    custom_tp1: false,
    custom_tp2: false,
    attach_bracket: el('autoBracketChk').checked,
    split: el('splitBracketChk').checked,
  };
  recalcPreview(preview);
}

async function submitPreview() {
  if (!preview) return;
  const p = preview;
  const res = await apiPost('/api/order/das-entry', {
    symbol: activeSymbol,
    action: p.action,
    entry_mode: 'lmt',
    entry_price: p.entry_price,
    stop_price: p.attach_bracket ? p.stop_price : null,
    tp1_price: p.attach_bracket ? p.tp1_price : null,
    tp2_price: (p.attach_bracket && p.split) ? p.tp2_price : null,
    qty: p.qty,
    attach_bracket: p.attach_bracket,
    split_bracket: p.split,
    tif: el('tifSelect').value || 'DAY',
    override_fat_finger: Boolean(el('overrideFarChk').checked),
  });
  if (res) {
    if (res.orders) for (const o of res.orders) ordersMap.set(o.order_id, o);
    if (res.order) ordersMap.set(res.order.order_id, res.order);
    syncOrders();
    showToast(`${p.action} ${p.qty} ${activeSymbol} submitted`, 'ok');
    clearPreview();
  }
}

async function modifyOrdersBatch(orders, newPrice) {
  const modifications = orders.map((o) => {
    const it = { order_id: o.order_id, symbol: activeSymbol };
    if (o.order_type === 'STP') it.new_stop_price = newPrice;
    else it.new_price = newPrice;
    return it;
  });
  const res = await apiPost('/api/order/modify-batch', { modifications });
  if (res && res.orders) {
    for (const o of res.orders) ordersMap.set(o.order_id, o);
    syncOrders();
    showToast(`Moved ${orders.map((o) => o.role).join('+')} → ${Number(newPrice).toFixed(currentSpec.price_decimals ?? 2)}`, 'ok');
  } else {
    const sy = await apiPost('/api/orders/sync', {});
    if (sy && sy.orders) {
      ordersMap.clear();
      for (const o of sy.orders) ordersMap.set(o.order_id, o);
      syncOrders();
    }
  }
}

const chart = new LiveChartEngine(el('chartContainer'), el('orderOverlayCanvas'), {
  onHoverBar: (b, indVals) => {
    const d = currentSpec.price_decimals ?? 2;
    el('hudOhlc').textContent = `O ${b.open.toFixed(d)} H ${b.high.toFixed(d)} L ${b.low.toFixed(d)} C ${b.close.toFixed(d)}`;
    if (indVals) renderHudLegend(indVals);
  },
  getRefEntry,
  projectStop: (side, stopPx) => {
    const entry = getRefEntry(side);
    return computeDasSizing(entry, stopPx, el('splitBracketChk').checked);
  },
  onStopPicked: (side, stopPx) => {
    const refEntry = getRefEntry(side);
    const isBuy = side === 'BUY';
    if ((isBuy && stopPx >= refEntry) || (!isBuy && stopPx <= refEntry)) {
      showToast(`${side} stop-loss must be ${isBuy ? 'below' : 'above'} entry ${refEntry.toFixed(currentSpec.price_decimals ?? 2)}`, 'err');
      return;
    }
    chart.pickingStopSide = null;
    chart.setInteractiveMode(false);
    el('longPickBtn').classList.remove('btn-warn');
    el('shortPickBtn').classList.remove('btn-warn');
    openPreview(side, 'lmt', stopPx);
  },
  onPreviewDrag: (field, px) => {
    if (!preview) return;
    if (field === 'tp1_price') preview.custom_tp1 = true;
    if (field === 'tp2_price') preview.custom_tp2 = true;
    preview[field] = px;
    recalcPreview(preview);
  },
  onOrdersModifyBatch: modifyOrdersBatch,
  onAvwapPicked: async (bar) => {
    chart.pickingAvwap = false;
    chart.setInteractiveMode(false);
    el('avwapPickBtn').classList.remove('btn-warn');
    if (bar && bar.time) {
      await addAvwap(bar.time);
    }
  },
});

async function addAvwap(anchorTs, label = '') {
  const res = await apiPost('/api/indicators/avwap/add', { symbol: activeSymbol, anchor_ts: Number(anchorTs), label });
  if (res && res.chart) {
    hydrateChartPayload(res.chart);
    renderIndicatorsDialog();
    showToast(`Anchored VWAP added on ${activeSymbol}`, 'ok');
  }
}

async function removeAvwap(id) {
  const res = await apiPost('/api/indicators/avwap/remove', { symbol: activeSymbol, id });
  if (res && res.chart) {
    hydrateChartPayload(res.chart);
    renderIndicatorsDialog();
    showToast('Removed Anchored VWAP', 'ok');
  }
}

function renderMontageQuote() {
  const q = quotesMap.get(activeSymbol) || {};
  const d = currentSpec.price_decimals ?? 2;
  const bid = Number(q.bid || 0);
  const ask = Number(q.ask || 0);
  const last = Number(q.last || 0);
  const pct = Number(q.pct_chg || 0);
  el('montageSymTag').textContent = activeSymbol;
  el('hudSym').textContent = activeSymbol;
  el('hudTf').textContent = activeTf;
  el('hudVenue').textContent = q.venue || 'SIM';
  el('mBid').textContent = bid > 0 ? bid.toFixed(d) : '—';
  el('mAsk').textContent = ask > 0 ? ask.toFixed(d) : '—';
  el('mBidSz').textContent = q.bid_size ? Math.round(q.bid_size) : '—';
  el('mAskSz').textContent = q.ask_size ? Math.round(q.ask_size) : '—';
  el('mLast').textContent = last > 0 ? last.toFixed(d) : '—';
  el('mChg').textContent = `${pct >= 0 ? '+' : ''}${pct.toFixed(2)}%`;
  el('mChg').className = `nbbo-chg ${pct >= 0 ? 'wl-up' : 'wl-dn'}`;
  el('mSprd').textContent = (bid > 0 && ask > 0) ? `Sprd ${(ask - bid).toFixed(d)}` : 'Sprd —';
  el('mHigh').textContent = q.high > 0 ? Number(q.high).toFixed(d) : '—';
  el('mLow').textContent = q.low > 0 ? Number(q.low).toFixed(d) : '—';
  el('mVol').textContent = q.volume > 0 ? Math.round(q.volume).toLocaleString() : '—';

  // OWL Time-Matched RVOL strip
  const rv = Number(q.rvol || 0);
  const fracPct = q.rvol_frac ? Math.round(Number(q.rvol_frac) * 100) : 100;
  const modeStr = q.rvol_mode === 'tm_gap' ? `tm gap ${fracPct}%`
    : (q.rvol_mode === 'tm_5m' ? `tm ${fracPct}%`
    : (q.rvol_mode === 'curve_gap' ? `gap ${fracPct}%`
    : (q.rvol_mode === 'curve' ? `est ${fracPct}%`
    : (q.rvol_mode || ''))));
  el('mRvol').textContent = rv > 0 ? `${rv.toFixed(2)}×${modeStr && modeStr !== 'settled' ? ` (${modeStr})` : ''}` : '—';
  el('mRvol').style.color = rv >= 1.5 ? '#4ade80' : (rv > 0 && rv <= 0.65 ? '#facc15' : '#f1f5f9');
  el('mRvolTod').textContent = q.rvol_tod != null ? `${Number(q.rvol_tod).toFixed(2)}×` : (q.rvol_mode === 'settled' ? 'Settled' : 'Curve');
  el('mAvgDvol').textContent = q.avg_dollar_vol_str || '—';
  const owlLbl = [q.owl_signal || 'Normal', q.hv_tag ? `~${q.hv_tag}` : ''].filter(Boolean).join('|');
  el('mOwlBadge').textContent = owlLbl;
  el('mOwlBadge').style.color = q.owl_color || '#cbd5e1';
  el('mOwlBadge').style.borderColor = q.owl_color || 'var(--border)';
}

function renderWatchlist() {
  const sel = el('wlSelect');
  const names = Object.keys(watchlists);
  if (sel.options.length !== names.length) {
    sel.innerHTML = names.map((n) => `<option value="${n}">${n}</option>`).join('');
  }
  sel.value = activeWatchlist;
  const meta = watchlists[activeWatchlist] || { symbols: [], editable: false };
  const syms = meta.symbols || [];
  el('wlCountLabel').textContent = `${syms.length}`;
  el('wlDelBtn').disabled = !meta.editable;

  const rows = syms.map((s) => {
    const q = quotesMap.get(s) || {};
    const bid = Number(q.bid || 0);
    const ask = Number(q.ask || 0);
    const last = Number(q.last || 0);
    const mid = (bid > 0 && ask > 0) ? 0.5 * (bid + ask) : 0;
    return {
      sym: s,
      last,
      mid,
      displayPx: last > 0 ? last : mid,
      pct_chg: Number(q.pct_chg || 0),
      volume: Number(q.volume || 0),
      rvol: Number(q.rvol || 0),
    };
  });
  rows.sort((a, b) => {
    const av = sortCol === 'symbol' ? a.sym : (sortCol === 'last' ? a.displayPx : a[sortCol]);
    const bv = sortCol === 'symbol' ? b.sym : (sortCol === 'last' ? b.displayPx : b[sortCol]);
    if (av < bv) return sortAsc ? -1 : 1;
    if (av > bv) return sortAsc ? 1 : -1;
    return 0;
  });

  const body = el('wlBody');
  body.innerHTML = rows.map((r) => {
    const cls = r.pct_chg >= 0 ? 'wl-up' : 'wl-dn';
    const volStr = r.volume >= 1e6 ? `${(r.volume / 1e6).toFixed(1)}M` : (r.volume >= 1e3 ? `${(r.volume / 1e3).toFixed(0)}k` : `${Math.round(r.volume)}`);
    const pxHtml = r.last > 0
      ? `${r.last.toFixed(2)}`
      : (r.mid > 0 ? `<span class="wl-mid" title="Mid quote (no last print yet)">${r.mid.toFixed(2)}</span>` : '—');
    const rvolTip = r.rvol > 0 ? ` title="RVOL ${r.rvol.toFixed(2)}×"` : '';
    return `
      <div class="wl-row ${r.sym === activeSymbol ? 'active' : ''}" data-sym="${r.sym}"${rvolTip}>
        <span class="wl-sym">${r.sym}</span>
        <span style="text-align:right">${pxHtml}</span>
        <span class="${cls}" style="text-align:right">${r.pct_chg >= 0 ? '+' : ''}${r.pct_chg.toFixed(2)}%</span>
        <span style="text-align:right;color:var(--text-muted)">${r.volume > 0 ? volStr : '—'}</span>
        <button type="button" class="wl-rm" data-rm="${r.sym}" title="${meta.editable ? 'Remove' : 'Create custom list to edit'}" ${meta.editable ? '' : 'style="visibility:hidden"'}>×</button>
      </div>
    `;
  }).join('');
  body.querySelectorAll('.wl-row').forEach((node) => {
    node.addEventListener('click', (e) => {
      if (e.target.dataset && e.target.dataset.rm) return;
      loadSymbol(node.dataset.sym);
    });
  });
  body.querySelectorAll('.wl-rm').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const res = await apiPost('/api/watchlist/edit', { action: 'remove', name: activeWatchlist, symbol: btn.dataset.rm });
      if (res) hydrateState(res);
    });
  });
}

function syncOrders() {
  const activeStatuses = ['PreSubmitted', 'Submitted', 'PendingSubmit', 'ApiPending', 'ValidationError'];
  const arr = [...ordersMap.values()].filter((o) => o.symbol === activeSymbol && activeStatuses.includes(o.status));
  chart.orders = arr;
  const pos = positionsMap.get(activeSymbol) || { qty: 0 };
  const exitSide = pos.qty > 0 ? 'SELL' : (pos.qty < 0 ? 'BUY' : null);
  const slExitQty = arr.filter((o) => (o.order_type === 'STP' || o.order_type === 'STP LMT') && (!exitSide || o.action === exitSide) && o.role !== 'ENTRY').reduce((s, o) => s + Number(o.qty || 0), 0);
  const tpExitQty = arr.filter((o) => o.order_type === 'LMT' && o.parent_id !== 0 && (!exitSide || o.action === exitSide)).reduce((s, o) => s + Number(o.qty || 0), 0);
  const overSized = (pos.qty === 0 && slExitQty > 0 && arr.some((o) => o.parent_id === 0 && (o.order_type === 'STP' || o.order_type === 'STP LMT')))
    || (pos.qty !== 0 && (slExitQty > Math.abs(pos.qty) || tpExitQty > Math.abs(pos.qty)));
  if (overSized) {
    el('ordersCountLabel').textContent = `${arr.length} open · ⚠ Exit>Pos`;
    el('ordersCountLabel').style.color = '#fbbf24';
    el('ordersCountLabel').title = `Warning: working exit qty (SL ${slExitQty} / TP ${tpExitQty}) exceeds position ${Math.abs(pos.qty)}`;
  } else {
    el('ordersCountLabel').textContent = `${arr.length} open`;
    el('ordersCountLabel').style.color = '';
    el('ordersCountLabel').title = '';
  }
  const list = el('ordersList');
  const d = currentSpec.price_decimals ?? 2;
  if (!arr.length) {
    list.innerHTML = '<span style="font-size:10px;color:var(--text-muted);padding:3px;">No open orders for ' + activeSymbol + '.</span>';
    return;
  }
  list.innerHTML = arr.map((o) => {
    const px = o.order_type === 'STP' ? o.stop_price : o.limit_price;
    return `
      <div class="order-item">
        <span style="color:#94a3b8">${o.role}</span>
        <span class="${o.action === 'BUY' ? 'wl-up' : 'wl-dn'}" style="font-weight:700">${o.action}</span>
        <span>${o.qty}</span>
        <span>${o.order_type}</span>
        <span>${px != null ? Number(px).toFixed(d) : 'MKT'}</span>
        <button type="button" data-cid="${o.order_id}" style="padding:0 4px;font-size:10px;">×</button>
      </div>
    `;
  }).join('');
  list.querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', async () => {
      const res = await apiPost('/api/order/cancel', { order_id: Number(b.dataset.cid) });
      if (res) showToast(`Cancelled #${b.dataset.cid}`, 'ok');
    });
  });
}

function syncPosition() {
  const pos = positionsMap.get(activeSymbol) || { qty: 0, avg_cost: 0, unrealized_pnl: 0, realized_pnl: 0 };
  chart.position = pos;
  const d = currentSpec.price_decimals ?? 2;
  el('posText').textContent = pos.qty === 0
    ? `FLAT 0 ${activeSymbol}`
    : `${pos.qty > 0 ? 'LONG' : 'SHORT'} ${Math.abs(pos.qty)} @ ${Number(pos.avg_cost).toFixed(d)}`;
  el('posText').style.color = pos.qty > 0 ? '#4ade80' : (pos.qty < 0 ? '#f87171' : '#e2e8f0');
  const u = Number(pos.unrealized_pnl || 0);
  const r = Number(pos.realized_pnl || 0);
  el('pnlText').textContent = `uPnL: ${u >= 0 ? '+' : ''}$${u.toFixed(2)} | rPnL: ${r >= 0 ? '+' : ''}$${r.toFixed(2)}`;
}

function updateHealth(h) {
  if (!h) return;
  const src = String(h.active_data_source || 'replay').toUpperCase();
  const exe = String(h.active_exec_target || 'sim').toUpperCase();
  el('dataSrcPill').textContent = `D: ${src}`;
  el('dataSrcPill').className = `pill ${src === 'IBKR' ? 'ok' : ''}`;
  el('execTargetPill').textContent = `E: ${exe}`;
  el('execTargetPill').className = `pill ${exe === 'IBKR' ? 'ok' : ''}`;
  const ibd = h.ibkr_data || {};
  const cap = (streamPlan && streamPlan.max_l1_lines) || ibd.max_lines || 60;
  const subCnt = ibd.connected ? (ibd.subscribed_count || 0) : ((streamPlan && streamPlan.streamed_count) || 0);
  el('l1CountPill').textContent = `L1 ${subCnt}/${cap}`;
  if (el('streamPoolBtn')) el('streamPoolBtn').textContent = `📡 ${subCnt}/${cap}`;
  updatePinBtn();
  if (document.activeElement !== el('maxL1Input') && cap) {
    el('maxL1Input').value = cap;
  }
  el('overnightChk').checked = Boolean(h.use_overnight);
  el('dlgOvernightChk').checked = Boolean(h.use_overnight);
  if (h.risk) {
    riskConfig = { ...riskConfig, ...h.risk };
    if (document.activeElement !== el('maxNotionalInput')) el('maxNotionalInput').value = riskConfig.max_notional_usd;
    if (document.activeElement !== el('eqFfPctInput')) el('eqFfPctInput').value = riskConfig.fat_finger_equity_pct;
    if (document.activeElement !== el('futFfTksInput')) el('futFfTksInput').value = riskConfig.fat_finger_ticks;
    el('dlgAllowOutsideRthChk').checked = Boolean(riskConfig.allow_outside_rth);
    el('dlgOvernightRouteChk').checked = Boolean(riskConfig.equity_overnight_routing);
    el('overrideFarChk').checked = Boolean(riskConfig.override_fat_finger);
    el('tifSelect').value = riskConfig.default_tif || 'DAY';
  }
  const ibe = h.ibkr_exec || {};
  const lines = [
    `DATA(322): ${ibd.connected ? `CONNECTED (${ibd.subscribed_count || 0}/${ibd.max_lines || 60} L1)` : 'OFFLINE'}`,
    `EXEC(321): ${ibe.connected ? `CONNECTED (${ibe.account_id || '?'})` : 'OFFLINE'}`,
  ];
  for (const d of (ibd.diagnostics || []).slice(-3)) lines.push(`[${d.code}] ${d.message}`);
  el('ibkrDiagBox').textContent = lines.join('\n');

  liveArmed = Boolean(h.risk && h.risk.live_armed);
  const isLive = Boolean(h.ibkr_config && h.ibkr_config.is_live_port);
  if (liveArmed && isLive && exe === 'IBKR') {
    el('modePill').textContent = '● LIVE';
    el('modePill').className = 'pill live';
    el('armLiveBtn').textContent = 'Lock Live';
  } else if (isLive && (exe === 'IBKR' || src === 'IBKR')) {
    el('modePill').textContent = '● LIVE (LOCKED)';
    el('modePill').className = 'pill warn';
    el('armLiveBtn').textContent = 'Unlock Live';
  } else if (exe === 'IBKR' || src === 'IBKR') {
    el('modePill').textContent = '● PAPER';
    el('modePill').className = 'pill ok';
    el('armLiveBtn').textContent = liveArmed ? 'Lock Live' : 'Unlock Live';
  } else {
    el('modePill').textContent = '● REPLAY';
    el('modePill').className = 'pill warn';
    el('armLiveBtn').textContent = liveArmed ? 'Lock Live' : 'Unlock Live';
  }
}

function hydrateChartPayload(payload) {
  if (!payload) return;
  activeSymbol = payload.symbol || activeSymbol;
  activeTf = payload.tf || activeTf;
  currentSpec = payload.instrument || currentSpec;
  el('symbolInput').value = activeSymbol;
  el('tfGroup').querySelectorAll('button').forEach((b) => b.classList.toggle('btn-active', b.dataset.tf === activeTf));

  const isFut = Boolean(currentSpec.is_future);
  if (lastAssetIsFuture !== isFut) {
    lastAssetIsFuture = isFut;
    el('stopTicksInput').value = String(isFut ? (riskConfig.default_stop_ticks || 12) : (riskConfig.default_equity_stop_ticks || 100));
    el('offsetInput').value = isFut ? String(currentSpec.min_tick) : '0.05';
  }
  if (payload.indicator_config) {
    indConfig = payload.indicator_config;
    const showBa = indConfig.show_bid_ask !== false;
    el('vwapChk').checked = Boolean(indConfig.show_vwap);
    el('lvlChk').checked = Boolean(indConfig.show_levels);
    if (el('bidAskChk')) el('bidAskChk').checked = showBa;
    if (el('indVwapChk')) el('indVwapChk').checked = Boolean(indConfig.show_vwap);
    if (el('indLvlChk')) el('indLvlChk').checked = Boolean(indConfig.show_levels);
    if (el('indBidAskChk')) el('indBidAskChk').checked = showBa;
    if (el('indOwlVolChk')) el('indOwlVolChk').checked = Boolean(indConfig.show_owl_volume);
  }
  if (payload.avwaps) symAvwaps = payload.avwaps;
  chart.setData(payload);
  const qNow = quotesMap.get(activeSymbol);
  if (qNow) chart.updateQuoteLines(Number(qNow.bid || 0), Number(qNow.ask || 0));
  renderHudLegend();
  renderMontageQuote();
  if (payload.orders) {
    ordersMap.clear();
    for (const o of payload.orders) ordersMap.set(o.order_id, o);
    syncOrders();
  }
  if (payload.positions) {
    positionsMap.clear();
    for (const p of payload.positions) positionsMap.set(p.symbol, p);
    syncPosition();
  }
  if (payload.health) updateHealth(payload.health);
  renderWatchlist();
}

function hydrateState(st) {
  if (!st) return;
  watchlists = st.watchlists || watchlists;
  activeWatchlist = st.active_watchlist || activeWatchlist;
  if (st.stream_plan) streamPlan = st.stream_plan;
  if (st.quotes) {
    for (const [s, q] of Object.entries(st.quotes)) quotesMap.set(s, q);
  }
  if (st.chart) {
    hydrateChartPayload({
      ...st.chart,
      orders: st.orders || [],
      positions: st.positions || [],
      health: st.health,
    });
  } else if (st.health) {
    updateHealth(st.health);
  }
  if (st.alerts) {
    alertRules = st.alerts.rules || alertRules;
    alertEvents = st.alerts.events || alertEvents;
    renderAlertsUi();
  }
  updatePinBtn();
  renderWatchlist();
}

function updatePinBtn() {
  const btn = el('wlPinBtn');
  if (!btn) return;
  const pinned = (streamPlan.streamed_watchlists || []).includes(activeWatchlist);
  btn.classList.toggle('pinned', pinned);
  btn.title = pinned
    ? `'${activeWatchlist}' IS streaming in background (click to unpin)`
    : `'${activeWatchlist}' is NOT pinned to background stream (click to pin)`;
}

function scopeLabel(scope) {
  if (!scope || scope === 'active' || scope === 'watchlist') return 'Active';
  if (scope.startsWith('list:')) return `WL: ${scope.slice(5)}`;
  return scope;
}

function populateAlertScopeSelect() {
  const sel = el('alertScopeSelect');
  if (!sel) return;
  const prev = sel.value || 'active';
  const names = Object.keys(watchlists);
  let html = '<option value="active">Active Watchlist (whichever is open)</option>';
  for (const n of names) {
    const pinned = (streamPlan.streamed_watchlists || []).includes(n);
    html += `<option value="list:${n}">Watchlist: ${n}${pinned ? ' 📡' : ''}</option>`;
  }
  html += '<option value="__ticker__">Single Ticker…</option>';
  sel.innerHTML = html;
  if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
  else sel.value = 'active';
  el('alertTickerInput').classList.toggle('hidden', sel.value !== '__ticker__');
}

function computeClientStreamPreview() {
  const cap = Math.max(1, Math.min(100, Number(el('streamCapInput').value) || 60));
  const checked = [...el('streamChecklist').querySelectorAll('input[type="checkbox"]:checked')].map((c) => c.value);
  const seen = new Set();
  for (const name of checked) {
    const meta = watchlists[name];
    if (!meta) continue;
    for (const s of (meta.symbols || [])) seen.add(s);
  }
  const total = seen.size;
  const pct = Math.min(100, Math.round((total / cap) * 100));
  el('streamCapSummary').textContent = `${total} / ${cap} unique tickers`;
  el('streamCapFill').style.width = `${pct}%`;
  el('streamCapFill').classList.toggle('over', total > cap);
  el('streamOverflowText').textContent = total > cap ? `⚠ ${total - cap} over cap (lower-priority lists trimmed)` : `${cap - total} free slots`;
}

function renderStreamDialog() {
  el('streamCapInput').value = streamPlan.max_l1_lines || 60;
  const box = el('streamChecklist');
  const pooled = new Set(streamPlan.streamed_watchlists || []);
  const names = Object.keys(watchlists);
  box.innerHTML = names.map((n) => {
    const meta = watchlists[n] || { symbols: [], source: 'preset' };
    const cnt = (meta.symbols || []).length;
    const isChecked = pooled.has(n);
    return `
      <label class="alert-row" style="cursor:pointer;">
        <span style="display:flex;align-items:center;gap:6px;flex:1;min-width:0;">
          <input type="checkbox" value="${n}" ${isChecked ? 'checked' : ''} />
          <strong style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${n}</strong>
          <span class="pill" style="font-size:9px;">${meta.source}</span>
        </span>
        <span style="font-family:var(--mono);font-size:10px;color:var(--text-muted);">${cnt} tickers</span>
      </label>
    `;
  }).join('');
  box.querySelectorAll('input[type="checkbox"]').forEach((c) => c.addEventListener('change', computeClientStreamPreview));
  computeClientStreamPreview();
}

async function loadSymbol(sym, tf = activeTf) {
  const mySeq = ++loadSeq;
  clearPreview();
  const ovn = el('overnightChk').checked;
  const data = await apiGet(`/api/bars?symbol=${encodeURIComponent(sym)}&tf=${encodeURIComponent(tf)}&use_overnight=${ovn}`);
  if (mySeq !== loadSeq) return; // Discard stale response from earlier click
  if (data) {
    if (data.quote) quotesMap.set(data.symbol, data.quote);
    hydrateChartPayload(data);
  }
}

function updateAlertBadge() {
  const badge = el('alertBadge');
  if (!badge) return;
  if (unreadAlerts > 0) {
    badge.textContent = unreadAlerts > 99 ? '99+' : String(unreadAlerts);
    badge.classList.remove('hidden');
  } else {
    badge.classList.add('hidden');
  }
}

function renderAlertsUi() {
  populateAlertScopeSelect();
  const rulesBox = el('alertRulesList');
  const pooledSet = new Set(streamPlan.streamed_watchlists || []);
  if (rulesBox) {
    if (!alertRules.length) {
      rulesBox.innerHTML = '<span style="font-size:10px;color:var(--text-muted);padding:4px;">No alert rules configured.</span>';
    } else {
      rulesBox.innerHTML = alertRules.map((r) => {
        const isList = r.scope && r.scope.startsWith('list:');
        const listName = isList ? r.scope.slice(5) : '';
        const notStreaming = isList && !pooledSet.has(listName);
        return `
        <div class="alert-row">
          <label style="display:flex;align-items:center;gap:6px;flex:1;min-width:0;cursor:pointer;">
            <input type="checkbox" data-toggle="${r.id}" ${r.enabled ? 'checked' : ''} />
            <span style="font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${r.name}</span>
            <span class="pill" style="font-size:9px;">${scopeLabel(r.scope)}</span>
            ${notStreaming ? `<button type="button" class="scope-warn" data-pin-wl="${listName}" title="Click to add '${listName}' to Live Stream Pool">⚠ not streaming</button>` : ''}
          </label>
          <span style="font-family:var(--mono);font-size:9.5px;color:var(--text-muted);">${r.condition}${r.condition.includes('ema') ? ` (${String(r.ma_period || '').toUpperCase()})` : (r.threshold ? ` ${r.threshold}` : '')}</span>
          <button type="button" data-del="${r.id}" class="btn-subtle" style="font-size:10px;padding:1px 5px;">×</button>
        </div>
      `;
      }).join('');
      rulesBox.querySelectorAll('button[data-pin-wl]').forEach((btn) => {
        btn.addEventListener('click', async (e) => {
          e.preventDefault();
          const wlName = btn.dataset.pinWl;
          const next = [...new Set([...(streamPlan.streamed_watchlists || []), wlName])];
          const res = await apiPost('/api/stream/config', { streamed_watchlists: next });
          if (res && res.stream_plan) {
            streamPlan = res.stream_plan;
            if (res.health) updateHealth(res.health);
            renderAlertsUi();
            showToast(`Added '${wlName}' to Live Stream Pool`, 'ok');
          }
        });
      });
      rulesBox.querySelectorAll('input[data-toggle]').forEach((chk) => {
        chk.addEventListener('change', async () => {
          const res = await apiPost('/api/alerts/rule/toggle', { id: chk.dataset.toggle, enabled: chk.checked });
          if (res && res.rules) { alertRules = res.rules; renderAlertsUi(); }
        });
      });
      rulesBox.querySelectorAll('button[data-del]').forEach((btn) => {
        btn.addEventListener('click', async () => {
          const res = await apiPost('/api/alerts/rule/delete', { id: btn.dataset.del });
          if (res && res.rules) { alertRules = res.rules; renderAlertsUi(); }
        });
      });
    }
  }
  const evBox = el('alertEventsList');
  if (evBox) {
    if (!alertEvents.length) {
      evBox.innerHTML = '<span style="font-size:10px;color:var(--text-muted);padding:4px;">No triggered alerts yet. Click Test Alert to verify toast &amp; sound.</span>';
    } else {
      evBox.innerHTML = [...alertEvents].reverse().map((ev) => `
        <div class="alert-ev ${ev.severity || 'warn'}" data-sym="${ev.symbol}" data-wl="${ev.watchlist || ''}" title="Click to jump to ${ev.symbol}">
          <span style="color:var(--text-muted)">${ev.time_str || ''}</span>
          <strong style="min-width:46px;">${ev.symbol}</strong>
          ${ev.watchlist ? `<span class="pill" style="font-size:8.5px;">${ev.watchlist}</span>` : ''}
          <span style="flex:1;">${ev.message}</span>
        </div>
      `).join('');
      evBox.querySelectorAll('.alert-ev').forEach((row) => {
        row.addEventListener('click', async () => {
          const sym = row.dataset.sym;
          const wl = row.dataset.wl;
          el('alertsDialog').close();
          if (wl && watchlists[wl] && wl !== activeWatchlist) {
            const st = await apiPost('/api/watchlist/select', { name: wl });
            if (st) {
              activeWatchlist = st.active_watchlist || wl;
              if (st.stream_plan) streamPlan = st.stream_plan;
              if (st.quotes) for (const [s, q] of Object.entries(st.quotes)) quotesMap.set(s, q);
              updatePinBtn();
              renderWatchlist();
            }
          }
          if (sym) loadSymbol(sym);
        });
      });
    }
  }
}

function connectWs() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/stream`);
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'init_state') hydrateState(msg.state);
    else if (msg.type === 'live_tick') {
      if (msg.quotes) {
        for (const [s, q] of Object.entries(msg.quotes)) quotesMap.set(s, q);
      }
      if (msg.bar && msg.symbol === activeSymbol && msg.tf === activeTf) {
        chart.updateLiveBar(msg.bar);
      }
      const aq = quotesMap.get(activeSymbol);
      if (aq) {
        chart.updateQuoteLines(Number(aq.bid || 0), Number(aq.ask || 0));
        flashPulseDot();
      }
      renderMontageQuote();
      renderWatchlist();
    } else if (msg.type === 'health_update') {
      if (msg.stream_plan) streamPlan = msg.stream_plan;
      if (msg.health) updateHealth(msg.health);
      updatePinBtn();
    } else if (msg.type === 'alert_triggered' && msg.alert) {
      alertEvents.push(msg.alert);
      if (alertEvents.length > 100) alertEvents.shift();
      if (!el('alertsDialog').open) {
        unreadAlerts += 1;
        updateAlertBadge();
      }
      renderAlertsUi();
      if (msg.alert.sound) playAlertChime();
      showToast(`🔔 ${msg.alert.message}`, msg.alert.severity || 'warn', () => loadSymbol(msg.alert.symbol));
    } else if (msg.type === 'orders_sync') {
      if (msg.symbol === activeSymbol) {
        ordersMap.clear();
        for (const o of msg.orders || []) ordersMap.set(o.order_id, o);
        syncOrders();
      }
      if (msg.positions) {
        positionsMap.clear();
        for (const p of msg.positions) positionsMap.set(p.symbol, p);
        syncPosition();
      }
    } else if (msg.type === 'order_state') {
      ordersMap.set(msg.order_id, msg);
      syncOrders();
    } else if (msg.type === 'position_state') {
      positionsMap.set(msg.symbol, msg);
      syncPosition();
    } else if (msg.type === 'diagnostic' && (msg.level === 'error' || msg.level === 'warn')) {
      showToast(`IBKR [${msg.code}]: ${msg.message}`, msg.level === 'error' ? 'err' : 'warn');
    }
  };
  ws.onclose = () => setTimeout(connectWs, 1800);
}

// --- Wire Controls ---
el('loadSymbolBtn').addEventListener('click', () => {
  const s = el('symbolInput').value.trim().toUpperCase();
  if (s) loadSymbol(s);
});
el('symbolInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    const s = el('symbolInput').value.trim().toUpperCase();
    if (s) loadSymbol(s);
  }
});
el('tfGroup').querySelectorAll('button').forEach((btn) => {
  btn.addEventListener('click', () => loadSymbol(activeSymbol, btn.dataset.tf));
});
['vwapChk', 'lvlChk', 'bidAskChk'].forEach((id) => {
  el(id).addEventListener('change', async () => {
    const showV = el('vwapChk').checked;
    const showL = el('lvlChk').checked;
    const showBa = el('bidAskChk').checked;
    indConfig.show_vwap = showV;
    indConfig.show_levels = showL;
    indConfig.show_bid_ask = showBa;
    if (el('indBidAskChk')) el('indBidAskChk').checked = showBa;
    chart.setOverlayFlags({ vwap: showV, levels: showL, bidAsk: showBa });
    if (showBa) {
      const qNow = quotesMap.get(activeSymbol);
      if (qNow) chart.updateQuoteLines(Number(qNow.bid || 0), Number(qNow.ask || 0));
    }
    renderHudLegend();
    await apiPost('/api/indicators/config', { show_vwap: showV, show_levels: showL, show_bid_ask: showBa });
  });
});
el('avwapPickBtn').addEventListener('click', () => {
  chart.pickingAvwap = !chart.pickingAvwap;
  chart.pickingStopSide = null;
  chart.setInteractiveMode(chart.pickingAvwap);
  el('avwapPickBtn').classList.toggle('btn-warn', chart.pickingAvwap);
  el('longPickBtn').classList.remove('btn-warn');
  el('shortPickBtn').classList.remove('btn-warn');
  if (chart.pickingAvwap) showToast('Click any bar on the chart to anchor a VWAP (Esc to cancel)', 'warn');
});
el('autoScaleBtn').addEventListener('click', () => chart.resetAutoScale());
el('overnightChk').addEventListener('change', () => loadSymbol(activeSymbol, activeTf));

// Watchlist Controls (non-blocking instant switch)
el('wlSelect').addEventListener('change', async (e) => {
  const res = await apiPost('/api/watchlist/select', { name: e.target.value });
  if (res) {
    watchlists = res.watchlists || watchlists;
    activeWatchlist = res.active_watchlist || e.target.value;
    if (res.stream_plan) streamPlan = res.stream_plan;
    if (res.quotes) for (const [s, q] of Object.entries(res.quotes)) quotesMap.set(s, q);
    if (res.health) updateHealth(res.health);
    updatePinBtn();
    renderWatchlist();
    if (res.symbol && res.symbol !== activeSymbol) loadSymbol(res.symbol);
  }
});
el('wlPinBtn').addEventListener('click', async () => {
  const cur = new Set(streamPlan.streamed_watchlists || []);
  const adding = !cur.has(activeWatchlist);
  if (adding) cur.add(activeWatchlist);
  else cur.delete(activeWatchlist);
  const res = await apiPost('/api/stream/config', { streamed_watchlists: [...cur] });
  if (res && res.stream_plan) {
    streamPlan = res.stream_plan;
    if (res.health) updateHealth(res.health);
    updatePinBtn();
    showToast(adding ? `Pinned '${activeWatchlist}' to Live Stream Pool` : `Unpinned '${activeWatchlist}'`, 'ok');
  }
});
el('wlNewBtn').addEventListener('click', async () => {
  const name = prompt('New watchlist name:');
  if (!name) return;
  const res = await apiPost('/api/watchlist/edit', { action: 'create', name, symbols: [activeSymbol] });
  if (res) { hydrateState(res); showToast(`Created watchlist '${name}'`, 'ok'); }
});
el('wlDelBtn').addEventListener('click', async () => {
  if (!confirm(`Delete custom watchlist '${activeWatchlist}'?`)) return;
  const res = await apiPost('/api/watchlist/edit', { action: 'delete', name: activeWatchlist });
  if (res) hydrateState(res);
});
el('wlAddBtn').addEventListener('click', async () => {
  const sym = el('wlAddInput').value.trim().toUpperCase();
  if (!sym) return;
  const target = (watchlists[activeWatchlist] && watchlists[activeWatchlist].editable) ? activeWatchlist : 'My Watchlist';
  if (!watchlists[target]) {
    await apiPost('/api/watchlist/edit', { action: 'create', name: target, symbols: [] });
  }
  const res = await apiPost('/api/watchlist/edit', { action: 'add', name: target, symbol: sym });
  if (res) { el('wlAddInput').value = ''; hydrateState(res); showToast(`Added ${sym} to ${target}`, 'ok'); }
});
document.querySelectorAll('.wl-head button[data-sort]').forEach((b) => {
  b.addEventListener('click', () => {
    if (sortCol === b.dataset.sort) sortAsc = !sortAsc;
    else { sortCol = b.dataset.sort; sortAsc = b.dataset.sort === 'symbol'; }
    renderWatchlist();
  });
});

// Risk presets & sync
el('presetRow').querySelectorAll('button[data-risk]').forEach((btn) => {
  btn.addEventListener('click', () => {
    el('sizingModeSelect').value = 'risk';
    el('riskDollarsInput').value = btn.dataset.risk;
    el('presetRow').querySelectorAll('button[data-risk]').forEach((b) => b.classList.toggle('btn-active', b === btn));
    if (preview) recalcPreview(preview);
    pushRisk();
  });
});

const pushRisk = () => apiPost('/api/risk/config', {
  sizing_mode: el('sizingModeSelect').value,
  default_risk_dollars: Number(el('riskDollarsInput').value) || 250,
  default_fixed_qty: Number(el('fixedQtyInput').value) || 100,
  default_tif: el('tifSelect').value || 'DAY',
  allow_outside_rth: Boolean(el('dlgAllowOutsideRthChk').checked),
  equity_overnight_routing: Boolean(el('dlgOvernightRouteChk').checked),
  split_bracket: Boolean(el('splitBracketChk').checked),
  auto_breakeven_on_tp1: Boolean(el('autoBeChk').checked),
  override_fat_finger: Boolean(el('overrideFarChk').checked),
  max_notional_usd: Number(el('maxNotionalInput').value) || 250000,
  fat_finger_equity_pct: Number(el('eqFfPctInput').value) || 5.0,
  fat_finger_ticks: Number(el('futFfTksInput').value) || 40,
});
[
  'sizingModeSelect', 'riskDollarsInput', 'fixedQtyInput', 'stopTicksInput', 'tifSelect',
  'splitBracketChk', 'autoBeChk', 'overrideFarChk', 'dlgAllowOutsideRthChk',
  'dlgOvernightRouteChk', 'maxNotionalInput', 'eqFfPctInput', 'futFfTksInput',
].forEach((id) => el(id).addEventListener('change', () => {
  if (preview) {
    preview.attach_bracket = el('autoBracketChk').checked;
    preview.split = el('splitBracketChk').checked;
    recalcPreview(preview);
  }
  pushRisk();
}));
['riskDollarsInput', 'fixedQtyInput', 'maxNotionalInput'].forEach((id) => {
  el(id).addEventListener('input', () => {
    riskConfig.max_notional_usd = Number(el('maxNotionalInput').value) || riskConfig.max_notional_usd;
    if (preview) recalcPreview(preview);
  });
});

// DAS Execution Buttons
async function triggerDasEntry(action, mode) {
  if (el('execModeSelect').value === '2step') {
    openPreview(action, mode);
    return;
  }
  const entry = getRefEntry(action);
  const stopTks = Number(el('stopTicksInput').value) || (currentSpec.is_future ? 12 : 100);
  const mt = currentSpec.min_tick || 0.01;
  const stopPx = action === 'BUY' ? entry - stopTks * mt : entry + stopTks * mt;
  const res = await apiPost('/api/order/das-entry', {
    symbol: activeSymbol,
    action,
    entry_mode: mode,
    offset: Number(el('offsetInput').value) || 0,
    stop_price: el('autoBracketChk').checked ? stopPx : null,
    attach_bracket: el('autoBracketChk').checked,
    split_bracket: el('splitBracketChk').checked,
    tif: el('tifSelect').value || 'DAY',
    override_fat_finger: Boolean(el('overrideFarChk').checked),
  });
  if (res) showToast(`${action} ${res.qty || ''} ${activeSymbol} sent`, 'ok');
}

el('buyAskBtn').addEventListener('click', () => triggerDasEntry('BUY', 'ask_plus'));
el('sellBidBtn').addEventListener('click', () => triggerDasEntry('SELL', 'bid_minus'));
el('longPickBtn').addEventListener('click', () => {
  chart.pickingStopSide = chart.pickingStopSide === 'BUY' ? null : 'BUY';
  chart.setInteractiveMode(Boolean(chart.pickingStopSide));
  el('longPickBtn').classList.toggle('btn-warn', chart.pickingStopSide === 'BUY');
  el('shortPickBtn').classList.remove('btn-warn');
});
el('shortPickBtn').addEventListener('click', () => {
  chart.pickingStopSide = chart.pickingStopSide === 'SELL' ? null : 'SELL';
  chart.setInteractiveMode(Boolean(chart.pickingStopSide));
  el('shortPickBtn').classList.toggle('btn-warn', chart.pickingStopSide === 'SELL');
  el('longPickBtn').classList.remove('btn-warn');
});
el('prevSendBtn').addEventListener('click', submitPreview);
el('prevCancelBtn').addEventListener('click', clearPreview);

async function runAction(action) {
  const res = await apiPost('/api/order/action', { symbol: activeSymbol, action });
  if (res) {
    showToast(`${action.toUpperCase()} ok`, 'ok');
    if (action === 'flatten') clearPreview();
  }
}
el('scale25Btn').addEventListener('click', () => runAction('scale_25'));
el('scale50Btn').addEventListener('click', () => runAction('scale_50'));
el('scale75Btn').addEventListener('click', () => runAction('scale_75'));
el('beBtn').addEventListener('click', () => runAction('breakeven'));
el('trailBarBtn').addEventListener('click', () => runAction('trail_prior_bar'));
el('cancelAllBtn').addEventListener('click', () => runAction('cancel_all'));
el('flattenBtn').addEventListener('click', () => runAction('flatten'));

// Dialogs
const connDialog = el('connDialog');
const armDialog = el('armLiveDialog');
const alertsDialog = el('alertsDialog');
const streamDialog = el('streamDialog');
const indicatorsDialog = el('indicatorsDialog');

function renderIndicatorsDialog() {
  if (!el('maConfigList')) return;
  el('avwapSymLbl').textContent = activeSymbol;
  el('indVwapChk').checked = Boolean(indConfig.show_vwap);
  el('indLvlChk').checked = Boolean(indConfig.show_levels);
  if (el('indBidAskChk')) el('indBidAskChk').checked = indConfig.show_bid_ask !== false;
  el('indOwlVolChk').checked = Boolean(indConfig.show_owl_volume);

  const maBox = el('maConfigList');
  const mas = indConfig.ma_configs || [];
  maBox.innerHTML = mas.map((m, idx) => `
    <div class="alert-row">
      <label style="display:flex;align-items:center;gap:6px;flex:1;cursor:pointer;">
        <input type="checkbox" data-ma-en="${idx}" ${m.enabled ? 'checked' : ''} />
        <strong style="color:${m.color}">${String(m.type).toUpperCase()} ${m.period}</strong>
      </label>
      <input type="color" data-ma-col="${idx}" value="${m.color}" style="width:30px;height:20px;padding:1px;" />
      <button type="button" data-ma-del="${idx}" class="btn-subtle" style="font-size:10px;padding:1px 5px;">×</button>
    </div>
  `).join('');

  const pushMas = async () => {
    const res = await apiPost('/api/indicators/config', {
      ma_configs: indConfig.ma_configs,
      show_vwap: el('indVwapChk').checked,
      show_levels: el('indLvlChk').checked,
      show_bid_ask: el('indBidAskChk').checked,
      show_owl_volume: el('indOwlVolChk').checked,
    });
    if (res && res.chart) {
      hydrateChartPayload(res.chart);
      renderIndicatorsDialog();
    }
  };
  maBox.querySelectorAll('input[data-ma-en]').forEach((c) => {
    c.addEventListener('change', () => { indConfig.ma_configs[Number(c.dataset.maEn)].enabled = c.checked; pushMas(); });
  });
  maBox.querySelectorAll('input[data-ma-col]').forEach((c) => {
    c.addEventListener('change', () => { indConfig.ma_configs[Number(c.dataset.maCol)].color = c.value; pushMas(); });
  });
  maBox.querySelectorAll('button[data-ma-del]').forEach((b) => {
    b.addEventListener('click', () => { indConfig.ma_configs.splice(Number(b.dataset.maDel), 1); pushMas(); });
  });

  const avBox = el('avwapList');
  if (!symAvwaps.length) {
    avBox.innerHTML = '<span style="font-size:10px;color:var(--text-muted);padding:4px;">No Anchored VWAPs for ' + activeSymbol + '.</span>';
  } else {
    avBox.innerHTML = symAvwaps.map((a) => `
      <div class="alert-row">
        <span style="display:flex;align-items:center;gap:6px;">
          <span class="leg-dot" style="background:${a.color}"></span>
          <strong>${a.label}</strong>
        </span>
        <button type="button" data-av-del="${a.id}" class="btn-subtle" style="font-size:10px;padding:1px 5px;">×</button>
      </div>
    `).join('');
    avBox.querySelectorAll('button[data-av-del]').forEach((b) => {
      b.addEventListener('click', () => removeAvwap(b.dataset.avDel));
    });
  }
}

el('indicatorsBtn').addEventListener('click', async () => {
  const res = await apiGet('/api/indicators/config');
  if (res) {
    if (res.config) indConfig = res.config;
    if (res.avwaps) symAvwaps = res.avwaps;
  }
  renderIndicatorsDialog();
  indicatorsDialog.showModal();
});
['indVwapChk', 'indLvlChk', 'indBidAskChk', 'indOwlVolChk'].forEach((id) => {
  el(id).addEventListener('change', async () => {
    const showBa = el('indBidAskChk').checked;
    if (el('bidAskChk')) el('bidAskChk').checked = showBa;
    const res = await apiPost('/api/indicators/config', {
      show_vwap: el('indVwapChk').checked,
      show_levels: el('indLvlChk').checked,
      show_bid_ask: showBa,
      show_owl_volume: el('indOwlVolChk').checked,
    });
    if (res && res.chart) hydrateChartPayload(res.chart);
  });
});
el('maAddBtn').addEventListener('click', async () => {
  const type = el('maAddType').value;
  const period = Math.max(2, Math.min(500, Number(el('maAddPeriod').value) || 10));
  const color = el('maAddColor').value || '#f472b6';
  const next = [...(indConfig.ma_configs || []), { id: `${type}_${period}_${Date.now().toString(36).slice(-3)}`, type, period, color, enabled: true }];
  const res = await apiPost('/api/indicators/config', { ma_configs: next });
  if (res && res.chart) {
    hydrateChartPayload(res.chart);
    renderIndicatorsDialog();
    showToast(`Added ${type.toUpperCase()} ${period}`, 'ok');
  }
});
el('avwapPickModalBtn').addEventListener('click', () => {
  indicatorsDialog.close();
  chart.pickingAvwap = true;
  chart.pickingStopSide = null;
  chart.setInteractiveMode(true);
  el('avwapPickBtn').classList.add('btn-warn');
  showToast('Click any bar on the chart to anchor a VWAP (Esc to cancel)', 'warn');
});
el('avwapHighBtn').addEventListener('click', async () => {
  const b = chart.getVisibleExtremeAnchor('high');
  if (b) { await addAvwap(b.time, `AVWAP Hi ${new Date(b.time * 1000).toISOString().slice(5, 10)}`); }
});
el('avwapLowBtn').addEventListener('click', async () => {
  const b = chart.getVisibleExtremeAnchor('low');
  if (b) { await addAvwap(b.time, `AVWAP Lo ${new Date(b.time * 1000).toISOString().slice(5, 10)}`); }
});
el('avwapClearBtn').addEventListener('click', async () => {
  const res = await apiPost('/api/indicators/avwap/clear', { symbol: activeSymbol });
  if (res && res.chart) { hydrateChartPayload(res.chart); renderIndicatorsDialog(); showToast(`Cleared AVWAPs for ${activeSymbol}`, 'ok'); }
});

const openStreamDialog = async () => {
  const res = await apiGet('/api/stream/config');
  if (res && res.stream_plan) streamPlan = res.stream_plan;
  renderStreamDialog();
  streamDialog.showModal();
};
el('l1CountPill').addEventListener('click', openStreamDialog);
el('streamPoolBtn').addEventListener('click', openStreamDialog);
el('streamCapInput').addEventListener('input', computeClientStreamPreview);
el('streamSaveBtn').addEventListener('click', async () => {
  const checked = [...el('streamChecklist').querySelectorAll('input[type="checkbox"]:checked')].map((c) => c.value);
  const cap = Math.max(1, Math.min(100, Number(el('streamCapInput').value) || 60));
  const res = await apiPost('/api/stream/config', { streamed_watchlists: checked, max_l1_lines: cap });
  if (res && res.stream_plan) {
    streamPlan = res.stream_plan;
    if (res.health) updateHealth(res.health);
    updatePinBtn();
    renderAlertsUi();
    streamDialog.close();
    showToast(`Streaming ${streamPlan.streamed_count}/${streamPlan.max_l1_lines} unique tickers across ${streamPlan.streamed_watchlists.length} list(s)`, 'ok');
  }
});

el('alertScopeSelect').addEventListener('change', () => {
  el('alertTickerInput').classList.toggle('hidden', el('alertScopeSelect').value !== '__ticker__');
});
el('alertsBtn').addEventListener('click', async () => {
  unreadAlerts = 0;
  updateAlertBadge();
  const res = await apiGet('/api/alerts');
  if (res) {
    alertRules = res.rules || alertRules;
    alertEvents = res.events || alertEvents;
  }
  renderAlertsUi();
  alertsDialog.showModal();
});
const toggleAlertMaWrap = () => {
  const cond = el('alertCondSelect').value;
  el('alertMaWrap').style.display = (cond.includes('ma') || cond.includes('ema')) ? 'flex' : 'none';
};
el('alertCondSelect').addEventListener('change', toggleAlertMaWrap);
toggleAlertMaWrap();

el('alertAddBtn').addEventListener('click', async () => {
  const cond = el('alertCondSelect').value;
  const rawSel = el('alertScopeSelect').value;
  const scope = rawSel === '__ticker__'
    ? (el('alertTickerInput').value.trim().toUpperCase() || activeSymbol)
    : rawSel;
  const maType = el('alertMaTypeSelect').value;
  const maLen = Math.max(2, Math.min(500, Number(el('alertMaLenInput').value) || 21));
  const thr = Number(el('alertThrInput').value) || 0;
  const isMa = cond.includes('ma') || cond.includes('ema');
  const name = el('alertNameInput').value.trim() || `${scopeLabel(scope)} · ${cond}${isMa ? ` ${maType.toUpperCase()}${maLen}` : (thr ? ` ${thr}` : '')}`;
  const res = await apiPost('/api/alerts/rule', {
    name,
    scope,
    condition: cond,
    ma_type: maType,
    ma_len: maLen,
    ma_period: `${maType}${maLen}`,
    threshold: thr,
    sound: Boolean(el('alertSoundChk').checked),
    auto_stream: Boolean(el('alertAutoStreamChk').checked),
  });
  if (res && res.rules) {
    alertRules = res.rules;
    if (res.stream_plan) streamPlan = res.stream_plan;
    el('alertNameInput').value = '';
    el('alertTickerInput').value = '';
    renderAlertsUi();
    updatePinBtn();
    showToast(res.stream_added ? `Added rule & pinned watchlist to stream pool` : `Added alert rule: ${name}`, 'ok');
  }
});
el('alertClearBtn').addEventListener('click', async () => {
  const res = await apiPost('/api/alerts/clear', {});
  if (res) { alertEvents = []; renderAlertsUi(); }
});
el('alertTestBtn').addEventListener('click', async () => {
  await apiPost('/api/alerts/test', { symbol: activeSymbol });
});
el('connModalBtn').addEventListener('click', () => connDialog.showModal());
el('connectApplyBtn').addEventListener('click', async () => {
  const res = await apiPost('/api/connection/connect', {
    mode: el('connMode').value,
    ibkr_target: el('ibkrTarget').value,
    use_overnight: Boolean(el('dlgOvernightChk').checked),
    max_l1_lines: Number(el('maxL1Input').value) || 60,
  });
  if (res && res.health) {
    hydrateState(res.state);
    showToast(`Mode: ${res.mode.toUpperCase()}`, 'ok');
    connDialog.close();
  } else {
    const h = await apiGet('/api/health');
    if (h) updateHealth(h);
  }
});
el('disconnectBtn').addEventListener('click', async () => {
  const res = await apiPost('/api/connection/disconnect', {});
  if (res && res.state) hydrateState(res.state);
  connDialog.close();
});
el('armLiveBtn').addEventListener('click', async () => {
  if (liveArmed) {
    await apiPost('/api/risk/arm-live', { armed: false });
    const h = await apiGet('/api/health');
    if (h) updateHealth(h);
    showToast('Live trading locked', 'ok');
  } else {
    el('liveConfirmInput').value = '';
    armDialog.showModal();
  }
});
el('confirmArmLiveBtn').addEventListener('click', async () => {
  const res = await apiPost('/api/risk/arm-live', { armed: true, confirmation: el('liveConfirmInput').value.trim() });
  if (res) {
    const h = await apiGet('/api/health');
    if (h) updateHealth(h);
    showToast('LIVE TRADING UNLOCKED', 'err');
    armDialog.close();
  }
});

// Hotkeys
window.addEventListener('keydown', (e) => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
  if (connDialog.open || armDialog.open || alertsDialog.open || streamDialog.open || indicatorsDialog.open) return;
  if (e.key === 'Enter' && preview) { e.preventDefault(); submitPreview(); }
  else if (e.key === 'Escape' && chart.pickingAvwap) {
    chart.pickingAvwap = false;
    chart.setInteractiveMode(false);
    el('avwapPickBtn').classList.remove('btn-warn');
  }
  else if (e.key === 'Escape' && preview) clearPreview();
  else if (e.key === 'Escape') runAction('cancel_all');
  else if (e.shiftKey && (e.key === 'B' || e.key === 'b')) triggerDasEntry('BUY', 'ask_plus');
  else if (e.shiftKey && (e.key === 'S' || e.key === 's')) triggerDasEntry('SELL', 'bid_minus');
  else if (e.shiftKey && (e.key === 'F' || e.key === 'f')) runAction('flatten');
  else if (e.key === 'e' || e.key === 'E') runAction('breakeven');
  else if (e.key === 'h' || e.key === 'H') runAction('scale_50');
  else if (e.key === 't' || e.key === 'T') runAction('trail_prior_bar');
});

window.addEventListener('resize', () => chart.resize());
connectWs();
