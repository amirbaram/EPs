import { PriceViewport, HeatmapCanvas } from './heatmap_canvas.js';
import { DomLadder } from './dom_ladder.js';
import { FlowOscillatorPanel } from './subpanels.js';
import { SIGNAL_META, describeEvent } from './signal_meta.js';

const viewport = new PriceViewport();
let ws = null;
let currentSymbol = 'MNQ';
let currentSpec = { symbol: 'MNQ', min_tick: 0.25, multiplier: 2.0, price_decimals: 2, is_future: true, is_micro_future: true, block_threshold: 50 };
let execSymbol = 'MNQ';
let execSpec = { ...currentSpec };
let tsPrints = [];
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
let lastAssetIsFuture = true;
let ordersMap = new Map();
let positionsMap = new Map();
let recentEvents = [];
let lutScheme = 'classic';
let contrastGain = 1.1;
let replayPlaying = true;
let recording = false;
let liveArmed = false;
let lastIbkrTarget = 'tws_paper';

const el = (id) => document.getElementById(id);

function hideToast() {
  clearTimeout(showToast._timer);
  const t = el('toast');
  if (t) t.className = 'toast';
}

function scheduleToastHide(ms) {
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(hideToast, ms);
}

function showToast(msg, kind = '') {
  const t = el('toast');
  t.innerHTML = '';
  const span = document.createElement('span');
  span.textContent = msg;
  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'toast-close';
  closeBtn.setAttribute('aria-label', 'Dismiss message');
  closeBtn.textContent = '×';
  closeBtn.addEventListener('click', hideToast);
  t.appendChild(span);
  t.appendChild(closeBtn);
  t.className = `toast show ${kind}`;
  showToast._lastKind = kind;
  const duration = kind === 'err' ? 12000 : (kind === 'warn' ? 8000 : 3500);
  scheduleToastHide(duration);
}

(() => {
  const t = el('toast');
  if (!t) return;
  t.addEventListener('mouseenter', () => clearTimeout(showToast._timer));
  t.addEventListener('mouseleave', () => {
    if (!t.classList.contains('show')) return;
    const rem = showToast._lastKind === 'err' || showToast._lastKind === 'warn' ? 4000 : 1500;
    scheduleToastHide(rem);
  });
})();

function getEffectiveOverrideFar() {
  return Boolean(
    (el('previewOverrideFarChk') && el('previewOverrideFarChk').checked) ||
    (el('overrideFatFingerChk') && el('overrideFatFingerChk').checked)
  );
}

function getEffectiveTif() {
  return (el('tifSelect') && el('tifSelect').value) || riskConfig.default_tif || 'DAY';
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

// --- Off-main-thread Heatmap Normalization Web Worker ---
const worker = new Worker('/static/heatmap_worker.js');

let previewBracket = null;

async function modifyOrdersBatch(orders, newPrice) {
  const modifications = orders.map((o) => {
    const item = { order_id: o.order_id, symbol: execSymbol };
    if (o.order_type === 'STP') item.new_stop_price = newPrice;
    else item.new_price = newPrice;
    return item;
  });
  const res = await apiPost('/api/order/modify-batch', { modifications });
  if (res && res.orders && res.orders.length) {
    for (const o of res.orders) ordersMap.set(o.order_id, o);
    syncOrdersToViews();
    const roleTag = orders.length > 1 ? orders.map((o) => o.role).join('+') : orders[0].role;
    showToast(`Moved ${roleTag} → ${Number(newPrice).toFixed(viewport.decimals)}`, 'ok');
  }
  if (!res || (res.errors && res.errors.length)) {
    // Re-sync with TWS so an order still open in TWS never vanishes from chart
    const sync = await apiPost('/api/orders/sync', {});
    if (sync && sync.orders) {
      ordersMap.clear();
      for (const o of sync.orders) ordersMap.set(o.order_id, o);
      syncOrdersToViews();
    }
  }
}

function computePreviewSizing(stopDist, split, refEntry = 0) {
  const mt = execSpec.min_tick || currentSpec.min_tick || 0.25;
  const mult = execSpec.multiplier || 1.0;
  const sizingMode = el('sizingModeSelect').value;
  const riskDollarsCfg = Number(el('riskDollarsInput').value) || 250;
  const fixedQty = Number(el('fixedQtyInput').value) || 1;
  let maxQ = execSpec.is_micro_future
    ? (Number(riskConfig.max_micro_futures_qty) || 100)
    : (execSpec.is_future
      ? (Number(riskConfig.max_futures_qty) || 20)
      : (Number(riskConfig.max_order_qty) || 1000));
  let capReason = 'max cap';
  const effEntry = Number(refEntry || viewport.anchorPrice || 0);
  if (!execSpec.is_future && effEntry > 0 && Number(riskConfig.max_notional_usd) > 0) {
    const notionalCap = Math.max(1, Math.floor(Number(riskConfig.max_notional_usd) / (effEntry * mult)));
    if (notionalCap < maxQ) {
      maxQ = notionalCap;
      capReason = 'notional cap';
    }
  }
  const perUnitRisk = stopDist * mult;
  let qtyCapped = false;
  let qty = 1;
  if (sizingMode === 'risk') {
    const calc = perUnitRisk > 0 ? Math.floor(riskDollarsCfg / perUnitRisk) : 1;
    qtyCapped = calc > maxQ;
    qty = Math.max(split ? 2 : 1, Math.min(maxQ, calc));
  } else {
    qty = Math.max(1, fixedQty);
  }
  return {
    qty,
    qtyCapped,
    capReason,
    perUnitRisk,
    notional: effEntry > 0 ? qty * effEntry * mult : 0,
    riskDollars: stopDist * qty * mult,
    stopTicks: Math.round(stopDist / mt),
    sizingMode,
  };
}

function recalcPreview(p, changedField = '') {
  if (!p) return;
  const mt = execSpec.min_tick || currentSpec.min_tick || 0.25;
  const mult = execSpec.multiplier || 1.0;
  const dec = viewport.decimals;
  const snap = (v) => Number((Math.round(Number(v) / mt) * mt).toFixed(dec));
  const isBuy = p.action === 'BUY';

  if (p.entry_price != null) p.entry_price = snap(p.entry_price);
  const refEntry = p.entry_price != null ? p.entry_price : snap(p.ref_price || viewport.anchorPrice);

  if (changedField === 'tp1_price') p.custom_tp1 = true;
  if (changedField === 'tp2_price') p.custom_tp2 = true;

  if (p.attach_bracket) {
    if (p.stop_price != null) {
      const snappedStop = snap(p.stop_price);
      p.stop_price = isBuy
        ? Math.min(snappedStop, snap(refEntry - mt))
        : Math.max(snappedStop, snap(refEntry + mt));
    } else {
      p.stop_price = snap(isBuy ? refEntry - mt : refEntry + mt);
    }
    const stopDist = Math.max(mt, Math.abs(refEntry - p.stop_price));
    if (changedField === 'entry_price' || changedField === 'stop_price' || !changedField) {
      if (!p.custom_tp1) p.tp1_price = snap(isBuy ? refEntry + stopDist : refEntry - stopDist);
      if (!p.custom_tp2) p.tp2_price = snap(isBuy ? refEntry + 2 * stopDist : refEntry - 2 * stopDist);
    }
    if (p.tp1_price != null) {
      const snappedTp1 = snap(p.tp1_price);
      p.tp1_price = isBuy
        ? Math.max(snappedTp1, snap(refEntry + mt))
        : Math.min(snappedTp1, snap(refEntry - mt));
    }
    if (p.tp2_price != null) {
      const snappedTp2 = snap(p.tp2_price);
      p.tp2_price = isBuy
        ? Math.max(snappedTp2, snap(refEntry + mt))
        : Math.min(snappedTp2, snap(refEntry - mt));
    }

    const sizing = computePreviewSizing(stopDist, p.split, refEntry);
    p.qty = sizing.qty;
    p.per_unit_risk = sizing.perUnitRisk;
    p.qty_capped = sizing.qtyCapped;
    p.cap_reason = sizing.capReason;
    p.notional = sizing.notional;
    p.risk_dollars = sizing.riskDollars;
    p.reward1_dollars = Math.abs((p.tp1_price ?? refEntry) - refEntry) * p.qty * mult;
    p.reward2_dollars = Math.abs((p.tp2_price ?? refEntry) - refEntry) * p.qty * mult;
    p.stop_ticks = sizing.stopTicks;
  } else {
    p.qty = Math.max(1, Number(el('fixedQtyInput').value) || 1);
    p.per_unit_risk = 0;
    p.qty_capped = false;
    p.cap_reason = '';
    p.notional = refEntry > 0 ? p.qty * refEntry * mult : 0;
    p.risk_dollars = 0;
  }

  heatmap.preview = p;
  dom.preview = p;

  // Render floating Preview Order Ticket HUD
  const hud = el('previewHud');
  hud.classList.remove('hidden');
  const proxySuffix = execSymbol !== currentSymbol ? ` (via ${currentSymbol})` : '';
  el('prevTitle').textContent = `${p.action} ${p.qty} ${execSymbol} (${p.order_type})${proxySuffix}`;
  el('prevTitle').style.color = isBuy ? '#4ade80' : '#f87171';
  const tpTarget = p.split ? p.tp2_price : p.tp1_price;
  const rr = (p.attach_bracket && p.stop_price != null && tpTarget != null && Math.abs(refEntry - p.stop_price) > 0)
    ? (Math.abs(tpTarget - refEntry) / Math.abs(refEntry - p.stop_price)).toFixed(2)
    : '—';
  el('prevRR').textContent = p.attach_bracket ? `R:R ${rr}` : 'NAKED';

  const modeTag = el('sizingModeSelect').value === 'risk' ? '$ Risk' : 'Fixed';
  const perCtTag = p.attach_bracket && p.per_unit_risk > 0 ? ` ($${p.per_unit_risk.toFixed(2)}/ct)` : '';
  const capTag = p.qty_capped ? ` (${p.cap_reason || 'max cap'})` : '';
  const qtyLabel = `${p.qty}${capTag}${perCtTag} (${modeTag})`;
  const notionalStr = p.notional > 0 ? `$${Math.round(p.notional).toLocaleString()}${p.qty_capped && p.cap_reason === 'notional cap' ? ' (cap)' : ''}` : '—';
  const rows = [
    ['Entry', p.order_type === 'MKT' ? `MKT (~${refEntry.toFixed(dec)})` : refEntry.toFixed(dec)],
    ['Units / Qty', qtyLabel],
    ['Notional', notionalStr],
  ];
  if (p.attach_bracket) {
    rows.push(['Stop-Loss', `${p.stop_price.toFixed(dec)} (${p.stop_ticks}t · -$${p.risk_dollars.toFixed(0)})`]);
    if (p.split) {
      rows.push(['TP1 (50%)', `${p.tp1_price.toFixed(dec)} (+$${(p.reward1_dollars * 0.5).toFixed(0)})`]);
      rows.push(['TP2 (50%)', `${p.tp2_price.toFixed(dec)} (+$${(p.reward2_dollars * 0.5).toFixed(0)})`]);
      rows.push(['Auto-BE on TP1', el('autoBeChk').checked ? 'ON' : 'OFF']);
    } else {
      rows.push(['TP (100%)', `${p.tp1_price.toFixed(dec)} (+$${p.reward1_dollars.toFixed(0)})`]);
    }
  }
  el('prevDetails').innerHTML = rows.map(([k, v]) => `<span style="color:var(--text-muted)">${k}</span><span style="text-align:right;font-weight:700">${v}</span>`).join('');

  // Mirror into bottom staging panel
  el('stageAction').value = p.action;
  el('stageQty').value = p.qty;
  el('stageEntryType').value = p.order_type;
  el('stageEntry').value = p.order_type === 'MKT' ? '' : refEntry;
  el('stageStop').value = p.attach_bracket ? p.stop_price : '';
  el('stageTp1').value = p.attach_bracket ? p.tp1_price : '';
  el('stageTp2').value = p.attach_bracket && p.split ? p.tp2_price : '';
  el('stagingTitle').textContent = `PREVIEW: ${p.action} ${p.qty} ${currentSymbol}`;
  el('stagingRiskBadge').textContent = p.attach_bracket ? `$${p.risk_dollars.toFixed(0)} risk` : 'No SL';
  el('stageSubmitBtn').disabled = false;
}

function openPreview(spec) {
  const isBuy = spec.action === 'BUY';
  const stopTicks = Number(el('stopTicksInput').value) || 12;
  const stopDist = stopTicks * (currentSpec.min_tick || 0.25);
  const refEntry = spec.limit_price ?? spec.stop_price ?? viewport.anchorPrice;
  previewBracket = {
    action: spec.action,
    order_type: spec.order_type,
    entry_price: spec.order_type === 'MKT' ? null : refEntry,
    ref_price: refEntry,
    stop_price: isBuy ? refEntry - stopDist : refEntry + stopDist,
    tp1_price: isBuy ? refEntry + stopDist : refEntry - stopDist,
    tp2_price: isBuy ? refEntry + 2 * stopDist : refEntry - 2 * stopDist,
    attach_bracket: el('autoBracketChk').checked,
    split: el('splitBracketChk').checked,
    custom_tp1: false,
    custom_tp2: false,
    qty: 1,
    risk_dollars: 0,
  };
  recalcPreview(previewBracket, '');
}

function cancelPreview() {
  previewBracket = null;
  heatmap.preview = null;
  heatmap.pickingSl = false;
  dom.preview = null;
  el('pickSlBtn').classList.remove('btn-warn');
  el('pickSlBtn').textContent = '🎯 Set SL on Chart';
  el('previewHud').classList.add('hidden');
  clearStagedBracket();
}

async function commitPreview() {
  if (!previewBracket) return;
  const p = previewBracket;
  if (p.attach_bracket) {
    const res = await apiPost('/api/order/bracket', {
      symbol: execSymbol,
      action: p.action,
      qty: p.qty,
      entry_type: p.order_type,
      entry_price: p.order_type === 'MKT' ? null : p.entry_price,
      stop_price: p.stop_price,
      tp1_price: p.tp1_price,
      tp2_price: p.split ? p.tp2_price : null,
      split_bracket: p.split,
      tif: getEffectiveTif(),
      adaptive: el('adaptiveSelect').value,
      override_fat_finger: getEffectiveOverrideFar(),
    });
    if (res && res.orders) {
      for (const o of res.orders) ordersMap.set(o.order_id, o);
      syncOrdersToViews();
      showToast(`Sent ${p.action} ${p.qty} ${execSymbol} bracket (${res.orders.length} legs)`, 'ok');
      cancelPreview();
    }
  } else {
    const res = await apiPost('/api/order/place', {
      symbol: execSymbol,
      action: p.action,
      order_type: p.order_type,
      qty: p.qty,
      limit_price: p.order_type === 'STP' ? null : p.entry_price,
      stop_price: p.order_type === 'STP' ? p.entry_price : null,
      tif: getEffectiveTif(),
      adaptive: el('adaptiveSelect').value,
      override_fat_finger: getEffectiveOverrideFar(),
    });
    if (res && res.order) {
      ordersMap.set(res.order.order_id, res.order);
      syncOrdersToViews();
      showToast(`Sent ${p.action} ${p.qty} ${execSymbol} ${p.order_type}`, 'ok');
      cancelPreview();
    }
  }
}

const heatmap = new HeatmapCanvas(el('heatmapCanvas'), viewport, {
  onAutoCenterChange: (val) => {
    el('autoCenterBtn').classList.toggle('btn-active', val);
  },
  onOrdersModifyBatch: modifyOrdersBatch,
  onPreviewChange: (p, field) => recalcPreview(p, field),
  onPickSlEnd: () => {
    el('pickSlBtn').classList.remove('btn-warn');
    el('pickSlBtn').textContent = '🎯 Set SL on Chart';
  },
  onInvalidSlPick: (action, entry) => {
    showToast(`${action} stop-loss must be ${action === 'BUY' ? 'below' : 'above'} entry ${Number(entry).toFixed(viewport.decimals)}`, 'err');
  },
  onProjectSl: (price) => {
    if (!previewBracket || !previewBracket.attach_bracket) return null;
    const refEntry = previewBracket.entry_price != null
      ? previewBracket.entry_price
      : (previewBracket.ref_price || viewport.anchorPrice);
    const mt = currentSpec.min_tick || 0.25;
    const stopDist = Math.max(mt, Math.abs(refEntry - price));
    return computePreviewSizing(stopDist, previewBracket.split, refEntry);
  },
  onEventClick: (ev) => stageFromEvent(ev.id),
});

const dom = new DomLadder(el('domCanvas'), viewport, {
  onPlaceOrder: async (spec) => {
    if (el('execModeSelect').value === '2step') {
      openPreview(spec);
      return;
    }
    const autoBracket = el('autoBracketChk').checked;
    const sizingMode = el('sizingModeSelect').value;
    const fixedQty = Number(el('fixedQtyInput').value) || 1;
    const px = spec.limit_price ?? spec.stop_price;

    if (autoBracket) {
      const isBuy = spec.action === 'BUY';
      const stopTicks = Number(el('stopTicksInput').value) || 12;
      const stopDist = stopTicks * viewport.minTick;
      const stopPx = Number((isBuy ? px - stopDist : px + stopDist).toFixed(viewport.decimals));
      const res = await apiPost('/api/order/bracket', {
        symbol: execSymbol,
        action: spec.action,
        qty: sizingMode === 'fixed' ? fixedQty : null,
        entry_type: spec.order_type,
        entry_price: px,
        stop_price: stopPx,
        split_bracket: el('splitBracketChk').checked,
        tif: getEffectiveTif(),
        adaptive: el('adaptiveSelect').value,
        override_fat_finger: getEffectiveOverrideFar(),
      });
      if (res && res.orders) {
        for (const o of res.orders) ordersMap.set(o.order_id, o);
        syncOrdersToViews();
        showToast(`${spec.action} ${execSymbol} bracket (${res.orders.length} legs) @ ${Number(px).toFixed(viewport.decimals)}`, 'ok');
      }
      return;
    }

    const res = await apiPost('/api/order/place', {
      symbol: execSymbol,
      action: spec.action,
      order_type: spec.order_type,
      qty: fixedQty,
      limit_price: spec.limit_price,
      stop_price: spec.stop_price,
      tif: getEffectiveTif(),
      adaptive: el('adaptiveSelect').value,
      override_fat_finger: getEffectiveOverrideFar(),
    });
    if (res && res.order) {
      ordersMap.set(res.order.order_id, res.order);
      syncOrdersToViews();
      showToast(`${spec.action} ${fixedQty} ${execSymbol} ${spec.order_type} @ ${Number(px).toFixed(viewport.decimals)}`, 'ok');
    }
  },
  onOrdersModifyBatch: modifyOrdersBatch,
  onPreviewChange: (p, field) => recalcPreview(p, field),
  onCancelLevel: async (price) => {
    const res = await apiPost('/api/order/cancel-level', { symbol: execSymbol, price });
    if (res) showToast(`Cancelled ${res.cancelled} order(s) @ ${price.toFixed(viewport.decimals)}`, 'ok');
  },
});

const osc = new FlowOscillatorPanel(el('oscCanvas'));

worker.onmessage = (ev) => {
  const msg = ev.data;
  if (!msg) return;
  if (msg.type === 'batch_result') {
    heatmap.pushColumns(msg.columns);
  } else if (msg.type === 'column_result') {
    heatmap.pushColumns([msg]);
  }
};

let sessionTotalVol = 0;

function renderOrdersCard(activeOrders) {
  const list = el('ordersList');
  if (!list) return;
  el('ordersSummaryLabel').textContent = `${activeOrders.length} open · Vol ${Math.round(sessionTotalVol)}`;
  list.innerHTML = '';
  if (!activeOrders.length) {
    list.innerHTML = '<span style="font-size:10px;color:var(--text-muted);padding:4px 0;">No active working orders — click DOM Buy/Sell or Stage a signal.</span>';
    return;
  }
  for (const o of activeOrders.slice(0, 12)) {
    const px = o.order_type === 'STP' ? o.stop_price : o.limit_price;
    const row = document.createElement('div');
    row.className = 'order-item';
    const actColor = o.action === 'BUY' ? '#4ade80' : '#f87171';
    const isHold = o.status === 'ValidationError' || o.status === 'ApiPending';
    const holdBadge = isHold ? ' <span style="color:#fbbf24;font-weight:700" title="TWS is holding this order — check API Precautions / Bypass">HOLD</span>' : '';
    row.innerHTML = `
      <span style="color:#94a3b8">${o.role}</span>
      <span style="color:${actColor};font-weight:700">${o.action}</span>
      <span>${o.qty}</span>
      <span>${o.order_type}</span>
      <span>${px != null ? Number(px).toFixed(viewport.decimals) : 'MKT'}${holdBadge}</span>
      <button type="button" title="Cancel #${o.order_id}" style="padding:0 5px;font-size:10px;">×</button>
    `;
    row.querySelector('button').addEventListener('click', async () => {
      const res = await apiPost('/api/order/cancel', { order_id: o.order_id });
      if (res) showToast(`Cancelled #${o.order_id}`, 'ok');
    });
    list.appendChild(row);
  }
}

function syncOrdersToViews() {
  const active = ['PreSubmitted', 'Submitted', 'PendingSubmit', 'ApiPending', 'ValidationError'];
  const arr = [...ordersMap.values()].filter((o) => o.symbol === execSymbol && active.includes(o.status));
  heatmap.orders = arr;
  dom.orders = arr;
  renderOrdersCard(arr);
}

function syncPositionToViews() {
  const pos = positionsMap.get(execSymbol) || { qty: 0, avg_cost: 0, unrealized_pnl: 0, realized_pnl: 0 };
  heatmap.position = pos;
  dom.position = pos;
  const tag = execSymbol !== currentSymbol ? ` ${execSymbol}` : '';
  el('posText').textContent = pos.qty === 0
    ? `FLAT 0${tag}`
    : `${pos.qty > 0 ? 'LONG' : 'SHORT'} ${Math.abs(pos.qty)}${tag} @ ${Number(pos.avg_cost).toFixed(viewport.decimals)}`;
  el('posText').style.color = pos.qty > 0 ? '#4ade80' : (pos.qty < 0 ? '#f87171' : '#e2e8f0');
  const u = Number(pos.unrealized_pnl || 0);
  const r = Number(pos.realized_pnl || 0);
  el('pnlText').textContent = `uPnL: ${u >= 0 ? '+' : ''}$${u.toFixed(2)} | rPnL: ${r >= 0 ? '+' : ''}$${r.toFixed(2)}`;
}

function updateHealthPills(h) {
  if (!h) return;
  const src = String(h.active_data_source || 'sim').toUpperCase();
  const exe = String(h.active_exec_target || 'sim').toUpperCase();
  el('dataSrcPill').textContent = `D: ${src}`;
  el('dataSrcPill').className = `pill ${src === 'IBKR' || src === 'SCHWAB' ? 'ok' : ''}`;
  el('execTargetPill').textContent = `E: ${exe}`;
  el('execTargetPill').className = `pill ${exe === 'IBKR' ? 'ok' : ''}`;

  const slots = (h.ibkr_data && h.ibkr_data.slots) || { depth_used: 0, max_depth_slots: 3, tbt_used: 0, max_tbt_slots: 5 };
  el('slotPill').textContent = `L2 ${slots.depth_used}/${slots.max_depth_slots}·TBT ${slots.tbt_used}/${slots.max_tbt_slots}`;

  const schwab = h.schwab || {};
  el('schwabPill').textContent = schwab.connected ? 'TOS: LIVE' : (schwab.configured ? 'TOS: READY' : 'TOS: OFF');
  el('schwabPill').className = `pill ${schwab.connected ? 'ok' : ''}`;
  el('schwabStatusBox').firstElementChild.textContent = schwab.connected
    ? `TOS/Schwab: Connected (${schwab.subscribed_books.length} books)`
    : (schwab.last_error || (schwab.configured ? 'Configured — token needed' : 'Not configured (set SCHWAB_APP_KEY/SECRET in .env)'));
  if (schwab.auth_url) el('schwabAuthLink').href = schwab.auth_url;

  const diagBox = el('ibkrDiagBox');
  if (diagBox) {
    const ibd = h.ibkr_data || {};
    const ibe = h.ibkr_exec || {};
    const lines = [
      `DATA(${ibd.client_id || 302}): ${ibd.connected ? 'CONNECTED' : 'OFFLINE'}${ibd.slots ? ` | Warm: ${(ibd.slots.warm_symbols || []).join(', ') || 'none'}` : ''}`,
      `EXEC(${ibe.client_id || 301}): ${ibe.connected ? `CONNECTED (${ibe.account_id || '?'})` : 'OFFLINE'}`,
    ];
    for (const d of (ibd.diagnostics || []).slice(-3)) {
      lines.push(`[${d.code}] ${d.message}`);
    }
    diagBox.textContent = lines.join('\n');
  }

  if (h.risk) {
    riskConfig = {
      max_order_qty: Number(h.risk.max_order_qty) || riskConfig.max_order_qty,
      max_futures_qty: Number(h.risk.max_futures_qty) || riskConfig.max_futures_qty,
      max_micro_futures_qty: Number(h.risk.max_micro_futures_qty) || riskConfig.max_micro_futures_qty,
      max_notional_usd: Number(h.risk.max_notional_usd) || riskConfig.max_notional_usd,
      fat_finger_equity_pct: Number(h.risk.fat_finger_equity_pct) || riskConfig.fat_finger_equity_pct,
      fat_finger_ticks: Number(h.risk.fat_finger_ticks) || riskConfig.fat_finger_ticks,
      override_fat_finger: Boolean(h.risk.override_fat_finger),
      default_stop_ticks: Number(h.risk.default_stop_ticks) || riskConfig.default_stop_ticks,
      default_equity_stop_ticks: Number(h.risk.default_equity_stop_ticks) || riskConfig.default_equity_stop_ticks,
      default_tif: h.risk.default_tif || riskConfig.default_tif,
      allow_outside_rth: h.risk.allow_outside_rth !== undefined ? Boolean(h.risk.allow_outside_rth) : riskConfig.allow_outside_rth,
      equity_overnight_routing: Boolean(h.risk.equity_overnight_routing),
    };
    const setIfIdle = (id, val) => {
      const node = el(id);
      if (node && document.activeElement !== node) node.value = val;
    };
    setIfIdle('maxNotionalInput', riskConfig.max_notional_usd);
    setIfIdle('eqFatFingerPctInput', riskConfig.fat_finger_equity_pct);
    setIfIdle('futFatFingerTicksInput', riskConfig.fat_finger_ticks);
    setIfIdle('tifSelect', riskConfig.default_tif);
    if (el('allowOutsideRthChk')) el('allowOutsideRthChk').checked = riskConfig.allow_outside_rth;
    if (el('overnightRouteChk')) el('overnightRouteChk').checked = riskConfig.equity_overnight_routing;
    if (el('overrideFatFingerChk')) el('overrideFatFingerChk').checked = riskConfig.override_fat_finger;
    if (el('previewOverrideFarChk')) el('previewOverrideFarChk').checked = riskConfig.override_fat_finger;
  }
  if (h.ibkr_config && h.ibkr_config.target) {
    lastIbkrTarget = h.ibkr_config.target;
  }
  liveArmed = Boolean(h.risk && h.risk.live_armed);
  const isLivePort = Boolean(h.ibkr_config && h.ibkr_config.is_live_port);
  if (liveArmed && isLivePort && exe === 'IBKR') {
    el('modePill').textContent = '● LIVE';
    el('modePill').className = 'pill live';
    el('armLiveBtn').textContent = 'Lock Live';
  } else if (exe === 'IBKR' || src === 'IBKR' || src === 'SCHWAB') {
    el('modePill').textContent = '● PAPER';
    el('modePill').className = 'pill ok';
    el('armLiveBtn').textContent = liveArmed ? 'Lock Live' : 'Unlock Live';
  } else {
    el('modePill').textContent = '● REPLAY';
    el('modePill').className = 'pill warn';
    el('armLiveBtn').textContent = liveArmed ? 'Lock Live' : 'Unlock Live';
  }

  recording = Boolean(h.recorder && h.recorder.enabled);
  el('recordBtn').classList.toggle('btn-active', recording);
  el('recordBtn').textContent = recording ? '⏹ Rec' : '● Rec';

  if (h.risk && h.risk.auto_breakeven_on_tp1 !== undefined) {
    el('autoBeChk').checked = Boolean(h.risk.auto_breakeven_on_tp1);
  }
}

function renderSignalTape() {
  const list = el('signalList');
  el('eventCountLabel').textContent = `${recentEvents.length} events`;
  list.innerHTML = '';
  for (let i = recentEvents.length - 1; i >= Math.max(0, recentEvents.length - 25); i--) {
    const ev = recentEvents[i];
    const row = document.createElement('div');
    row.className = 'signal-row';
    const d = new Date(Number(ev.ts_ns) / 1e6);
    const tstr = d.toTimeString().slice(0, 8);
    const cls = ev.bias === 'bull' ? 'sig-bull' : (ev.bias === 'bear' ? 'sig-bear' : 'sig-neutral');
    const desc = describeEvent(ev);
    row.title = `${desc.title}: ${desc.meaning} (${ev.summary})`;
    row.innerHTML = `
      <span style="color:var(--text-muted)">${tstr}</span>
      <span class="${cls}">${desc.shortLabel}</span>
      <span>${ev.score}</span>
      <span>${Number(ev.price).toFixed(viewport.decimals)}${ev.level_context ? ` ${ev.level_context}` : ''}</span>
      <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${ev.summary}</span>
      <button type="button" style="padding:1px 6px;font-size:10px;">Stage</button>
    `;
    row.querySelector('button').addEventListener('click', () => stageFromEvent(ev.id));
    list.appendChild(row);
  }
}

function clearStagedBracket() {
  el('stageEntry').value = '';
  el('stageStop').value = '';
  el('stageTp1').value = '';
  el('stageTp2').value = '';
  el('stagingTitle').textContent = 'Armed Bracket Staging (Manual Confirm Only)';
  el('stagingRiskBadge').textContent = '$0 risk';
  el('stageSubmitBtn').disabled = true;
}

async function stageFromEvent(eventId) {
  const res = await apiPost('/api/order/stage-from-event', { event_id: eventId });
  if (!res || !res.staged) return;
  const s = res.staged;
  el('stageAction').value = s.action;
  el('stageQty').value = s.qty;
  el('stageEntry').value = s.entry_price;
  el('stageStop').value = s.stop_price;
  el('stageTp1').value = s.tp1_price;
  el('stageTp2').value = s.tp2_price;
  el('stagingTitle').textContent = `STAGED: ${s.event_type} ${s.level_context || ''} (${s.score}/100)`;
  el('stagingRiskBadge').textContent = `$${Number(s.risk_dollars).toFixed(0)} risk`;
  el('stageSubmitBtn').disabled = false;
  showToast(`Staged ${s.action} ${s.qty} ${s.symbol} @ ${s.entry_price}`, 'ok');
}

function formatBboPill(bb, ba, lastPx) {
  const b = Number(bb || 0);
  const a = Number(ba || 0);
  const l = Number(lastPx || 0);
  if (b > 0 && a > 0) {
    return `BBO: ${b.toFixed(viewport.decimals)} / ${a.toFixed(viewport.decimals)}`;
  }
  if (l > 0) {
    return `LAST: ${l.toFixed(viewport.decimals)} (CLOSED)`;
  }
  return 'BBO: — / —';
}

function updateTapeSpeedPill(tape) {
  const pill = el('tapeSpeedPill');
  if (!pill || !tape) return;
  const pps = Number(tape.prints_per_sec || 0);
  const sz = Number(tape.speed_z || 0);
  pill.textContent = `${pps.toFixed(0)}p/s`;
  pill.className = `pill ${sz >= 2.5 ? 'warn' : ''}`;
  pill.title = `${pps.toFixed(1)} prints/sec · ${Math.round(tape.vol_per_sec || 0)} vol/sec (${sz >= 0 ? '+' : ''}${sz.toFixed(1)}σ)`;
}

function renderTimeAndSales() {
  const list = el('tsList');
  if (!list) return;
  const minSz = Math.max(1, Number((el('tsMinSizeInput') && el('tsMinSizeInput').value) || 1));
  const blkThr = Number(currentSpec.block_threshold || 50);
  const rows = [];
  for (let i = tsPrints.length - 1; i >= 0 && rows.length < 40; i--) {
    const t = tsPrints[i];
    if (t.unreported || t.size < minSz) continue;
    const d = new Date(Number(t.ts_ns) / 1e6);
    const tstr = d.toTimeString().slice(0, 8);
    const isBlock = t.size >= blkThr;
    const cls = `ts-row ${t.side === 'buy' ? 'buy' : (t.side === 'sell' ? 'sell' : '')}${isBlock ? ' block' : ''}`;
    rows.push(
      `<div class="${cls}"><span>${tstr}</span><span>${Number(t.price).toFixed(viewport.decimals)}</span><span style="text-align:right">${Math.round(t.size)}</span><span style="text-align:right;font-size:8.5px">${isBlock ? 'BLK' : ''}</span></div>`,
    );
  }
  list.innerHTML = rows.join('');
}

function syncExecChoices(choices) {
  const sel = el('execSymbolSelect');
  const wrap = el('execSymbolWrap');
  if (!sel) return;
  const list = (choices && choices.length) ? choices : [currentSymbol];
  sel.innerHTML = '';
  for (const sym of list) {
    const opt = document.createElement('option');
    opt.value = sym;
    opt.textContent = sym;
    sel.appendChild(opt);
  }
  sel.value = list.includes(execSymbol) ? execSymbol : list[0];
  if (wrap) wrap.classList.toggle('proxy', sel.value !== currentSymbol);
}

function hydrateState(st) {
  if (!st) return;
  currentSymbol = st.symbol;
  currentSpec = st.instrument || currentSpec;
  execSymbol = st.exec_symbol || currentSymbol;
  execSpec = st.exec_instrument || currentSpec;
  syncExecChoices(st.exec_choices);
  heatmap.blockThreshold = Number(currentSpec.block_threshold || 50);
  updateTapeSpeedPill(st.tape);
  const nowIsFuture = Boolean(currentSpec.is_future);
  if (nowIsFuture !== lastAssetIsFuture) {
    lastAssetIsFuture = nowIsFuture;
    const hr = (st.health && st.health.risk) || riskConfig;
    el('stopTicksInput').value = String(nowIsFuture ? (hr.default_stop_ticks || 12) : (hr.default_equity_stop_ticks || 100));
  }
  viewport.minTick = currentSpec.min_tick || 0.25;
  viewport.decimals = currentSpec.price_decimals || 2;
  viewport.groupTicks = st.group_ticks || 1;
  el('groupTicksSelect').value = String(viewport.groupTicks);
  el('symbolSelect').value = currentSymbol;

  worker.postMessage({ type: 'reset' });
  heatmap.resetData();
  osc.reset();

  ordersMap.clear();
  for (const o of st.orders || []) ordersMap.set(o.order_id, o);
  positionsMap.clear();
  for (const p of st.positions || []) positionsMap.set(p.symbol, p);
  recentEvents = st.recent_events || [];
  heatmap.events = recentEvents;

  const defaultMinDot = currentSpec.min_tick < 0.05 ? 50 : 5;
  el('minDotInput').value = String(defaultMinDot);
  heatmap.minBubbleSize = defaultMinDot;

  const bf = st.backfill || {};
  heatmap.levels = bf.structural_levels || {};
  dom.levels = heatmap.levels;
  if (bf.profile && bf.profile.total_volume) sessionTotalVol = bf.profile.total_volume;
  const lastCol = (bf.columns && bf.columns.length) ? bf.columns[bf.columns.length - 1] : null;
  const lastTr = (bf.trades && bf.trades.length) ? bf.trades[bf.trades.length - 1] : null;
  if (lastCol) {
    heatmap.setLiveBook(lastCol.bids || [], lastCol.asks || []);
    const bb = Number(lastCol.bbo_bid || 0);
    const ba = Number(lastCol.bbo_ask || 0);
    el('bboPill').textContent = formatBboPill(bb, ba, (lastTr && lastTr.price) || (bf.profile && bf.profile.poc) || 0);
    dom.updateMarket({
      bbo_bid: bb,
      bbo_ask: ba,
      structural_levels: heatmap.levels,
      book: {
        bids: lastCol.bids || [],
        asks: lastCol.asks || [],
        profile: (bf.profile && bf.profile.levels) || [],
      },
      profile: bf.profile || null,
    });
  } else {
    el('bboPill').textContent = formatBboPill(0, 0, (lastTr && lastTr.price) || (bf.profile && bf.profile.poc) || 0);
  }
  if (bf.profile) {
    const pocStr = bf.profile.poc != null ? Number(bf.profile.poc).toFixed(viewport.decimals) : '—';
    const vwapStr = bf.profile.vwap ? Number(bf.profile.vwap).toFixed(viewport.decimals) : '—';
    el('profText').textContent = `POC: ${pocStr} | VWAP: ${vwapStr}`;
  }
  const anchorCandidate =
    (lastCol && lastCol.bbo_bid && lastCol.bbo_ask ? 0.5 * (lastCol.bbo_bid + lastCol.bbo_ask) : 0) ||
    (bf.profile && bf.profile.poc ? bf.profile.poc : 0) ||
    (bf.profile && bf.profile.vwap ? bf.profile.vwap : 0) ||
    (lastTr ? lastTr.price : 0) ||
    currentSpec.base_price ||
    viewport.anchorPrice;
  viewport.anchorPrice = viewport.snapPrice(anchorCandidate);
  if (bf.columns && bf.columns.length) {
    worker.postMessage({
      type: 'batch',
      id: Date.now(),
      columns: bf.columns,
      minTick: viewport.minTick,
      contrast: contrastGain,
      scheme: lutScheme,
    });
  }
  if (bf.trades && bf.trades.length) {
    heatmap.pushTrades(bf.trades);
    tsPrints = bf.trades.slice(-120);
  } else {
    tsPrints = [];
  }
  renderTimeAndSales();
  syncOrdersToViews();
  syncPositionToViews();
  updateHealthPills(st.health);
  renderSignalTape();
}

function connectWs() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/stream`);
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'init_state') {
      hydrateState(msg.state);
    } else if (msg.type === 'market_frame') {
      if (msg.symbol !== currentSymbol) return;
      if (viewport.autoCenter && msg.bbo_bid > 0 && msg.bbo_ask > 0) {
        viewport.anchorPrice = viewport.snapPrice(0.5 * (msg.bbo_bid + msg.bbo_ask));
      }
      el('bboPill').textContent = formatBboPill(msg.bbo_bid, msg.bbo_ask, msg.last_price);
      heatmap.levels = msg.structural_levels || {};
      dom.updateMarket(msg);
      if (msg.profile) {
        sessionTotalVol = msg.profile.total_volume || sessionTotalVol;
        el('ordersSummaryLabel').textContent = `${heatmap.orders.length} open · Vol ${Math.round(sessionTotalVol)}`;
        const pocStr = msg.profile.poc != null ? Number(msg.profile.poc).toFixed(viewport.decimals) : '—';
        const vwapStr = msg.profile.vwap ? Number(msg.profile.vwap).toFixed(viewport.decimals) : '—';
        el('profText').textContent = `POC: ${pocStr} | VWAP: ${vwapStr}`;
        osc.push(msg.profile.cvd, (msg.ofi && msg.ofi.ofi_z) || 0, msg.tape);
      }
      if (msg.tape) updateTapeSpeedPill(msg.tape);
      if (msg.book) {
        heatmap.setLiveBook(msg.book.bids || [], msg.book.asks || []);
        worker.postMessage({
          type: 'column',
          ts_ns: msg.ts_ns,
          bbo_bid: msg.bbo_bid,
          bbo_ask: msg.bbo_ask,
          bids: msg.book.bids || [],
          asks: msg.book.asks || [],
          minTick: viewport.minTick,
          contrast: contrastGain,
          scheme: lutScheme,
        });
      }
      if (msg.trades && msg.trades.length) {
        heatmap.pushTrades(msg.trades);
        for (const t of msg.trades) {
          if (!t.unreported) tsPrints.push(t);
        }
        if (tsPrints.length > 160) tsPrints.splice(0, tsPrints.length - 160);
        renderTimeAndSales();
      }
    } else if (msg.type === 'orders_sync') {
      if (msg.symbol === execSymbol) {
        for (const [oid, o] of [...ordersMap.entries()]) {
          if (o.symbol === msg.symbol) ordersMap.delete(oid);
        }
        for (const o of msg.orders || []) ordersMap.set(o.order_id, o);
        syncOrdersToViews();
      }
      if (msg.positions) {
        positionsMap.clear();
        for (const p of msg.positions) positionsMap.set(p.symbol, p);
        syncPositionToViews();
      }
    } else if (msg.type === 'order_state') {
      ordersMap.set(msg.order_id, msg);
      syncOrdersToViews();
    } else if (msg.type === 'position_state') {
      positionsMap.set(msg.symbol, msg);
      syncPositionToViews();
    } else if (msg.type === 'detector_event') {
      if (msg.symbol === currentSymbol) {
        msg._seq = Math.max(0, heatmap.colCounter - 1);
        recentEvents.push(msg);
        if (recentEvents.length > 80) recentEvents.shift();
        heatmap.events = recentEvents;
        renderSignalTape();
      }
    } else if (msg.type === 'diagnostic' && (msg.level === 'error' || msg.level === 'warn')) {
      showToast(`IBKR [${msg.code}]: ${msg.message}`, msg.level === 'error' ? 'err' : 'warn');
    }
  };
  ws.onclose = () => setTimeout(connectWs, 1800);
}

// --- Load EPs Watchlists into Symbol Picker ---
async function loadWatchlists() {
  try {
    const resp = await fetch('/api/watchlists');
    const data = await resp.json();
    const grp = el('epsWatchlistGroup');
    grp.innerHTML = '';
    for (const item of (data.watchlists && data.watchlists.eps_watchlist) || []) {
      const opt = document.createElement('option');
      opt.value = item.symbol;
      opt.textContent = item.symbol;
      grp.appendChild(opt);
    }
  } catch { /* ignore offline */ }
}

// --- Wire UI Controls ---
async function selectSymbol(sym) {
  const res = await apiPost('/api/symbol/select', {
    symbol: sym,
    group_ticks: Number(el('groupTicksSelect').value) || undefined,
  });
  if (res) hydrateState(res);
}

el('symbolSelect').addEventListener('change', (e) => selectSymbol(e.target.value));
el('execSymbolSelect').addEventListener('change', async (e) => {
  const res = await apiPost('/api/symbol/exec-target', { exec_symbol: e.target.value });
  if (res) {
    execSymbol = res.exec_symbol || e.target.value;
    execSpec = res.exec_instrument || execSpec;
    syncExecChoices(res.exec_choices);
    ordersMap.clear();
    for (const o of res.orders || []) ordersMap.set(o.order_id, o);
    syncOrdersToViews();
    syncPositionToViews();
    if (previewBracket) recalcPreview(previewBracket, '');
    showToast(`Execution contract: ${execSymbol}${execSymbol !== currentSymbol ? ` (charting ${currentSymbol})` : ''}`, 'ok');
  }
});
el('tsMinSizeInput').addEventListener('input', renderTimeAndSales);
el('loadSymbolBtn').addEventListener('click', () => {
  const s = el('customSymbolInput').value.trim().toUpperCase();
  if (s) selectSymbol(s);
});
el('groupTicksSelect').addEventListener('change', (e) => {
  viewport.groupTicks = Number(e.target.value) || 1;
  selectSymbol(currentSymbol);
});
el('lutSelect').addEventListener('change', (e) => { lutScheme = e.target.value; });
el('contrastSlider').addEventListener('input', (e) => { contrastGain = Number(e.target.value) || 1.1; });
el('signalModeSelect').addEventListener('change', (e) => { heatmap.signalMode = e.target.value; });
el('minDotInput').addEventListener('change', (e) => { heatmap.minBubbleSize = Math.max(1, Number(e.target.value) || 1); });
el('showLevelsChk').addEventListener('change', (e) => { heatmap.showLevels = e.target.checked; });
el('autoCenterBtn').addEventListener('click', () => {
  viewport.autoCenter = !viewport.autoCenter;
  el('autoCenterBtn').classList.toggle('btn-active', viewport.autoCenter);
});
el('replayPlayBtn').addEventListener('click', async () => {
  replayPlaying = !replayPlaying;
  el('replayPlayBtn').textContent = replayPlaying ? '⏸' : '▶';
  await apiPost('/api/replay/control', { action: replayPlaying ? 'play' : 'pause' });
});
el('replaySpeedSelect').addEventListener('change', (e) => {
  apiPost('/api/replay/control', { action: 'speed', speed: Number(e.target.value) });
});
el('recordBtn').addEventListener('click', async () => {
  const res = await apiPost('/api/replay/control', { action: recording ? 'record_stop' : 'record_start' });
  if (res && res.health) updateHealthPills(res.health);
});

// Risk settings sync
const pushRisk = () => {
  const isFut = Boolean(currentSpec.is_future);
  const maxNotional = Number(el('maxNotionalInput').value) || 250000;
  const eqFfPct = Number(el('eqFatFingerPctInput').value) || 5.0;
  const futFfTks = Number(el('futFatFingerTicksInput').value) || 40;
  const overFar = Boolean(el('overrideFatFingerChk').checked);
  const tifVal = el('tifSelect').value || 'DAY';
  const allowOutsideRth = Boolean(el('allowOutsideRthChk').checked);
  const overnightRoute = Boolean(el('overnightRouteChk').checked);
  riskConfig.max_notional_usd = maxNotional;
  riskConfig.fat_finger_equity_pct = eqFfPct;
  riskConfig.fat_finger_ticks = futFfTks;
  riskConfig.override_fat_finger = overFar;
  riskConfig.default_tif = tifVal;
  riskConfig.allow_outside_rth = allowOutsideRth;
  riskConfig.equity_overnight_routing = overnightRoute;
  const body = {
    sizing_mode: el('sizingModeSelect').value,
    default_risk_dollars: Number(el('riskDollarsInput').value) || 250,
    default_fixed_qty: Number(el('fixedQtyInput').value) || 1,
    adaptive_mode: el('adaptiveSelect').value,
    split_bracket: el('splitBracketChk').checked,
    auto_breakeven_on_tp1: el('autoBeChk').checked,
    reverse_unlocked: el('unlockReverseChk').checked,
    max_notional_usd: maxNotional,
    fat_finger_equity_pct: eqFfPct,
    fat_finger_ticks: futFfTks,
    override_fat_finger: overFar,
    default_tif: tifVal,
    allow_outside_rth: allowOutsideRth,
    equity_overnight_routing: overnightRoute,
  };
  if (isFut) body.default_stop_ticks = Number(el('stopTicksInput').value) || 12;
  else body.default_equity_stop_ticks = Number(el('stopTicksInput').value) || 100;
  return apiPost('/api/risk/config', body);
};
[
  'sizingModeSelect', 'riskDollarsInput', 'fixedQtyInput', 'stopTicksInput',
  'adaptiveSelect', 'splitBracketChk', 'autoBeChk', 'unlockReverseChk',
  'tifSelect', 'allowOutsideRthChk', 'overnightRouteChk', 'overrideFatFingerChk',
  'maxNotionalInput', 'eqFatFingerPctInput', 'futFatFingerTicksInput',
].forEach((id) => el(id).addEventListener('change', pushRisk));
el('maxNotionalInput').addEventListener('input', () => {
  riskConfig.max_notional_usd = Number(el('maxNotionalInput').value) || 250000;
  if (previewBracket) recalcPreview(previewBracket, '');
});
el('previewOverrideFarChk').addEventListener('change', () => {
  const checked = Boolean(el('previewOverrideFarChk').checked);
  if (el('overrideFatFingerChk')) el('overrideFatFingerChk').checked = checked;
  riskConfig.override_fat_finger = checked;
  pushRisk();
});
el('overrideFatFingerChk').addEventListener('change', () => {
  if (el('previewOverrideFarChk')) el('previewOverrideFarChk').checked = Boolean(el('overrideFatFingerChk').checked);
});

// Action buttons
const execAction = async (action) => {
  const isEntry = ['join_bid', 'join_ask', 'lift_ask', 'hit_bid'].includes(action);
  if (isEntry && el('execModeSelect').value === '2step') {
    const lastCol = heatmap.columns.length ? heatmap.columns[heatmap.columns.length - 1] : null;
    const bb = lastCol ? lastCol.bbo_bid : viewport.anchorPrice;
    const ba = lastCol ? lastCol.bbo_ask : viewport.anchorPrice;
    const map = {
      join_bid: { action: 'BUY', order_type: 'LMT', limit_price: bb || viewport.anchorPrice, stop_price: null },
      join_ask: { action: 'SELL', order_type: 'LMT', limit_price: ba || viewport.anchorPrice, stop_price: null },
      lift_ask: { action: 'BUY', order_type: 'MKT', limit_price: null, stop_price: null },
      hit_bid: { action: 'SELL', order_type: 'MKT', limit_price: null, stop_price: null },
    };
    openPreview(map[action]);
    return;
  }
  const autoBracket = el('autoBracketChk').checked;
  const sizingMode = el('sizingModeSelect').value;
  const fixedQty = Number(el('fixedQtyInput').value) || 1;
  const res = await apiPost('/api/order/action', {
    symbol: execSymbol,
    action,
    qty: (isEntry && autoBracket && sizingMode === 'risk') ? null : fixedQty,
    attach_bracket: isEntry && autoBracket,
  });
  if (res) {
    if (res.order) {
      ordersMap.set(res.order.order_id, res.order);
      syncOrdersToViews();
    } else if (res.orders) {
      for (const o of res.orders) ordersMap.set(o.order_id, o);
      syncOrdersToViews();
    }
    showToast(`${action.toUpperCase()} executed`, 'ok');
    if (action === 'flatten') cancelPreview();
  }
};
el('joinBidBtn').addEventListener('click', () => execAction('join_bid'));
el('joinAskBtn').addEventListener('click', () => execAction('join_ask'));
el('liftAskBtn').addEventListener('click', () => execAction('lift_ask'));
el('hitBidBtn').addEventListener('click', () => execAction('hit_bid'));
el('breakevenBtn').addEventListener('click', () => execAction('breakeven'));
el('scale50Btn').addEventListener('click', () => execAction('scale_50'));
el('reverseBtn').addEventListener('click', () => execAction('reverse'));
el('cancelAllBtn').addEventListener('click', () => execAction('cancel_all'));
el('flattenBtn').addEventListener('click', () => execAction('flatten'));

el('stageStop').addEventListener('input', () => {
  el('stageSubmitBtn').disabled = !(Number(el('stageStop').value) > 0);
});

// Armed Staging Bracket Submit
el('stageSubmitBtn').addEventListener('click', async () => {
  const entry = Number(el('stageEntry').value);
  const stop = Number(el('stageStop').value);
  const tp1 = el('stageTp1').value ? Number(el('stageTp1').value) : null;
  const tp2 = el('stageTp2').value ? Number(el('stageTp2').value) : null;
  if (!stop) return showToast('Stop price required for bracket.', 'err');
  const res = await apiPost('/api/order/bracket', {
    symbol: execSymbol,
    action: el('stageAction').value,
    qty: Number(el('stageQty').value) || undefined,
    entry_type: el('stageEntryType').value,
    entry_price: el('stageEntryType').value === 'MKT' ? null : entry,
    stop_price: stop,
    tp1_price: tp1,
    tp2_price: tp2,
    split_bracket: el('splitBracketChk').checked,
    tif: getEffectiveTif(),
    adaptive: el('adaptiveSelect').value,
    override_fat_finger: getEffectiveOverrideFar(),
  });
  if (res) {
    showToast(`Bracket submitted (${res.orders.length} legs)`, 'ok');
    clearStagedBracket();
  }
});

// Native <dialog> Modals
const connDialog = el('connDialog');
const armDialog = el('armLiveDialog');
const legendDialog = el('legendDialog');

function populateLegend() {
  const body = el('legendBody');
  if (!body || body.childElementCount > 0) return;
  for (const [, m] of Object.entries(SIGNAL_META)) {
    const card = document.createElement('div');
    card.style.cssText = 'padding:6px 8px;border:1px solid var(--border);border-radius:4px;background:rgba(17,26,46,0.55);line-height:1.38;';
    card.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:2px;">
        <strong>${m.title}</strong>
        <span style="font-family:var(--mono);font-size:10px;color:#cbd5e1;">
          <span style="color:#4ade80">▲${m.short}</span> / <span style="color:#f87171">▼${m.short}</span>
        </span>
      </div>
      <div style="color:#bbf7d0;font-size:10.3px;">▲ ${m.bullMeaning}</div>
      <div style="color:#fecaca;font-size:10.3px;">▼ ${m.bearMeaning}</div>
    `;
    body.appendChild(card);
  }
}

if (el('legendModalBtn') && legendDialog) {
  el('legendModalBtn').addEventListener('click', () => {
    populateLegend();
    legendDialog.showModal();
  });
}
el('connModalBtn').addEventListener('click', () => {
  if (lastIbkrTarget) el('ibkrTarget').value = lastIbkrTarget;
  connDialog.showModal();
});
el('connectApplyBtn').addEventListener('click', async () => {
  const res = await apiPost('/api/connection/connect', {
    mode: el('connMode').value,
    ibkr_target: el('ibkrTarget').value,
    data_routing_mode: el('routingMode').value,
    connect_schwab: el('connMode').value === 'hybrid',
    equity_venue_override: el('venueOverride').value,
    use_extra_bidask_tbt: el('extraBidAskChk').checked,
  });
  if (res && res.health) {
    updateHealthPills(res.health);
    if (res.state) hydrateState(res.state);
    showToast(`Mode: ${res.mode.toUpperCase()}`, 'ok');
    connDialog.close();
  } else {
    try {
      const h = await (await fetch('/api/health')).json();
      updateHealthPills(h);
    } catch { /* ignore */ }
  }
});
el('disconnectBtn').addEventListener('click', async () => {
  const res = await apiPost('/api/connection/disconnect', {});
  if (res && res.health) updateHealthPills(res.health);
  connDialog.close();
});
el('armLiveBtn').addEventListener('click', async () => {
  if (liveArmed) {
    await apiPost('/api/risk/arm-live', { armed: false });
    const h = await (await fetch('/api/health')).json();
    updateHealthPills(h);
    showToast('Live trading locked', 'ok');
  } else {
    el('liveConfirmInput').value = '';
    armDialog.showModal();
  }
});
el('confirmArmLiveBtn').addEventListener('click', async () => {
  const conf = el('liveConfirmInput').value.trim();
  const res = await apiPost('/api/risk/arm-live', { armed: true, confirmation: conf });
  if (res) {
    const h = await (await fetch('/api/health')).json();
    updateHealthPills(h);
    showToast('LIVE TRADING UNLOCKED', 'err');
    armDialog.close();
  }
});

el('pickSlBtn').addEventListener('click', () => {
  if (!previewBracket) return;
  heatmap.pickingSl = !heatmap.pickingSl;
  el('pickSlBtn').classList.toggle('btn-warn', heatmap.pickingSl);
  el('pickSlBtn').textContent = heatmap.pickingSl ? 'Click Chart Price for SL...' : '🎯 Set SL on Chart';
});
el('previewSendBtn').addEventListener('click', commitPreview);
el('previewCancelBtn').addEventListener('click', cancelPreview);
['sizingModeSelect', 'riskDollarsInput', 'fixedQtyInput', 'stopTicksInput', 'autoBracketChk', 'splitBracketChk', 'autoBeChk']
  .forEach((id) => el(id).addEventListener('change', () => {
    if (previewBracket) {
      previewBracket.attach_bracket = el('autoBracketChk').checked;
      previewBracket.split = el('splitBracketChk').checked;
      recalcPreview(previewBracket, '');
    }
  }));
['riskDollarsInput', 'fixedQtyInput'].forEach((id) => {
  el(id).addEventListener('input', () => {
    if (previewBracket) recalcPreview(previewBracket, '');
  });
});
el('stopTicksInput').addEventListener('input', () => {
  const ticks = Number(el('stopTicksInput').value);
  if (previewBracket && previewBracket.attach_bracket && ticks > 0) {
    const mt = currentSpec.min_tick || 0.25;
    const refEntry = previewBracket.entry_price != null
      ? previewBracket.entry_price
      : (previewBracket.ref_price || viewport.anchorPrice);
    previewBracket.stop_price = previewBracket.action === 'BUY'
      ? refEntry - ticks * mt
      : refEntry + ticks * mt;
    recalcPreview(previewBracket, 'stop_price');
  }
});

// Keyboard Hotkeys (disabled while typing inside inputs/dialogs)
window.addEventListener('keydown', (e) => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
  if (connDialog.open || armDialog.open || (legendDialog && legendDialog.open)) return;
  if (e.key === 'Enter' && previewBracket) { e.preventDefault(); commitPreview(); }
  else if (e.key === 'Escape' && previewBracket) cancelPreview();
  else if (e.key === 'b' || e.key === 'B') execAction('join_bid');
  else if (e.key === 's' || e.key === 'S') execAction('join_ask');
  else if (e.key === 'e' || e.key === 'E') execAction('breakeven');
  else if (e.key === 'h' || e.key === 'H') execAction('scale_50');
  else if (e.key === 'Escape') execAction('cancel_all');
  else if (e.shiftKey && (e.key === 'F' || e.key === 'f')) execAction('flatten');
});

// Resize handling + 60 FPS Render Loop
const onResize = () => {
  heatmap.resize();
  dom.resize();
  osc.resize();
};
window.addEventListener('resize', onResize);

function renderLoop() {
  heatmap.render();
  dom.render();
  osc.render();
  requestAnimationFrame(renderLoop);
}

// Boot
clearStagedBracket();
loadWatchlists();
connectWs();
requestAnimationFrame(renderLoop);
