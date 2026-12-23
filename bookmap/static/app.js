import { PriceViewport, HeatmapCanvas } from './heatmap_canvas.js?v=13';
import { DomLadder } from './dom_ladder.js?v=7';
import { FlowOscillatorPanel } from './subpanels.js';
import { SIGNAL_META, describeEvent } from './signal_meta.js?v=6';

const viewport = new PriceViewport();
let ws = null;
const tabId = (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function')
  ? `tab_${crypto.randomUUID().slice(0, 12)}`
  : `tab_${Math.random().toString(36).slice(2, 10)}_${Date.now().toString(36)}`;
window.__bmTabId = tabId;
const urlParams = new URLSearchParams(window.location.search);
let pendingInitialSymbol = (urlParams.get('symbol') || '').trim().toUpperCase().replace(/^\//, '');
let showNewTabNotice = urlParams.get('new_tab') === '1';
let currentSymbol = pendingInitialSymbol || 'MNQ';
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
  default_stop_pts: 0,
  default_tif: 'DAY',
  allow_outside_rth: true,
  equity_overnight_routing: false,
};
let lastAssetIsFuture = true;
let lastSymbolFamily = 'NQ';

function symbolFamily(sym) {
  const s = String(sym || 'MNQ').toUpperCase();
  if (['NQ', 'MNQ', 'NNQ'].includes(s)) return 'NQ';
  if (['ES', 'MES', 'NES'].includes(s)) return 'ES';
  if (['GC', 'MGC', '1OZ'].includes(s)) return 'GC';
  if (['SI', 'SIL', 'SIC'].includes(s)) return 'SI';
  if (['BTC', 'MBT'].includes(s)) return 'BTC';
  if (['ETH', 'MET'].includes(s)) return 'ETH';
  return s;
}

function defaultStopPtsForSpec(spec) {
  const s = String((spec && spec.symbol) || 'MNQ').toUpperCase();
  if (['NQ', 'MNQ', 'NNQ'].includes(s)) return 25.0;
  if (['ES', 'MES', 'NES'].includes(s)) return 5.0;
  if (['GC', 'MGC', '1OZ'].includes(s)) return 5.0;
  if (['SI', 'SIL', 'SIC'].includes(s)) return 0.20;
  if (s === 'CL') return 0.25;
  if (['BTC', 'MBT'].includes(s)) return 200.0;
  if (['ETH', 'MET'].includes(s)) return 15.0;
  if (spec && !spec.is_future) return 1.00;
  return Number(((spec && spec.min_tick) || 0.25) * 12);
}

function getStopPtsDist() {
  const execMt = execSpec.min_tick || currentSpec.min_tick || 0.25;
  const raw = Number(el('stopPtsInput') && el('stopPtsInput').value);
  return Math.max(execMt, (Number.isFinite(raw) && raw > 0) ? raw : defaultStopPtsForSpec(currentSpec));
}
let ordersMap = new Map();
let positionsMap = new Map();
let recentEvents = [];
let edgeEvents = [];
let zoneAlertHistory = [];
let signalTab = 'edge';
let unreadEdgeAlerts = 0;
let unreadZoneAlerts = 0;
let lastLoggedTapeRegime = 'NEUTRAL';
let lastLoggedTapeTs = 0;
const lastThinLogByZone = new Map();
let zoneHudLastRenderMs = 0;
let zoneHudLastHtml = '';
const zoneHudLatchedThin = new Map();

function isEdgeEvent(ev) {
  if (!ev) return false;
  const t = ev.event_type;
  if (t === 'CLIMAX_REVERSAL' || t === 'TAPE_REGIME' || t === 'BOOK_THIN_ZONE') return true;
  if (t === 'DELTA_EXTREME' || t === 'IMBALANCE' || t === 'ABSORPTION') {
    return Boolean(currentSpec && currentSpec.is_future);
  }
  return false;
}

function pushEdgeEvent(ev, markUnread = true) {
  edgeEvents.push(ev);
  if (edgeEvents.length > 100) edgeEvents.shift();
  if (markUnread && signalTab !== 'edge') unreadEdgeAlerts += 1;
}
let soundEnabled = (() => {
  try { return localStorage.getItem('bm_sound_enabled') !== '0'; } catch { return true; }
})();
let audioCtx = null;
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

function showToast(msg, kind = '', action = null) {
  const t = el('toast');
  t.innerHTML = '';
  const span = document.createElement('span');
  span.textContent = msg;
  t.appendChild(span);
  if (action && action.label && typeof action.onClick === 'function') {
    const actBtn = document.createElement('button');
    actBtn.type = 'button';
    actBtn.className = 'toast-action';
    actBtn.textContent = action.label;
    actBtn.addEventListener('click', () => {
      hideToast();
      action.onClick();
    });
    t.appendChild(actBtn);
  }
  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'toast-close';
  closeBtn.setAttribute('aria-label', 'Dismiss message');
  closeBtn.textContent = '×';
  closeBtn.addEventListener('click', hideToast);
  t.appendChild(closeBtn);
  t.className = `toast show ${kind}`;
  showToast._lastKind = kind;
  const duration = (action ? 7000 : (kind === 'err' ? 12000 : (kind === 'warn' ? 8000 : 3500)));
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

// --- Off-main-thread Heatmap Normalization Web Worker + Backpressure ---
const worker = new Worker('/static/heatmap_worker.js?v=2');
let workerInFlight = 0;
let pendingWorkerMsg = null;
let lastHiddenWorkerMs = 0;

// --- Event-driven, visibility-aware, max-30-FPS dirty render scheduler ---
let renderDirty = true;
let renderImmediate = false;
let rafScheduled = false;
let lastRenderMs = 0;
let hiddenDomDirty = false;

function markDirty(immediate = false) {
  renderDirty = true;
  if (immediate) renderImmediate = true;
  if (document.hidden || rafScheduled) return;
  rafScheduled = true;
  requestAnimationFrame(renderFrame);
}

function renderFrame(ts) {
  rafScheduled = false;
  if (document.hidden || !renderDirty) return;
  // Cap passive streaming redraws at ~30 FPS (32ms) to save GPU/battery; interactive drags/hover paint immediately
  if (!renderImmediate && (ts - lastRenderMs) < 32) {
    rafScheduled = true;
    requestAnimationFrame(renderFrame);
    return;
  }
  renderDirty = false;
  renderImmediate = false;
  lastRenderMs = ts;
  heatmap.render();
  dom.render();
  osc.render();
}

function dispatchWorkerColumn(payload) {
  const now = Date.now();
  if (document.hidden) {
    if ((now - lastHiddenWorkerMs) < 500) {
      pendingWorkerMsg = payload;
      return;
    }
    lastHiddenWorkerMs = now;
  }
  if (workerInFlight >= 2) {
    pendingWorkerMsg = payload;
    return;
  }
  workerInFlight += 1;
  worker.postMessage(payload);
}

let previewBracket = null;

function formatOrderTypeTag(otype, action) {
  const ot = String(otype || 'LMT').toUpperCase();
  if (ot === 'MKT') return action === 'BUY' ? 'MKT (Lift)' : 'MKT (Hit)';
  return ot;
}

function formatOrderTypeLong(otype, action) {
  const ot = String(otype || 'LMT').toUpperCase();
  if (ot === 'MKT') return action === 'BUY' ? 'Market (Lift)' : 'Market (Hit)';
  if (ot === 'STP') return 'Stop (STP)';
  if (ot === 'STP LMT') return 'Stop Limit (STP LMT)';
  return 'Limit (LMT)';
}

function orderTypeChoicesForRole(role) {
  const r = String(role || 'ENTRY').toUpperCase();
  if (r.startsWith('SL')) return ['STP', 'STP LMT'];
  if (r.startsWith('TP')) return ['LMT', 'MKT'];
  return ['LMT', 'MKT', 'STP', 'STP LMT'];
}

const ACTIVE_ORDER_STATUSES = ['PreSubmitted', 'Submitted', 'PendingSubmit', 'ApiPending', 'ValidationError'];
const MAX_ORDER_UNDO = 15;
const orderUndoStacks = new Map();

function isOrderStillOpen(oid) {
  const o = ordersMap.get(Number(oid));
  return Boolean(o && ACTIVE_ORDER_STATUSES.includes(o.status));
}

function snapshotOrderForUndo(o) {
  return {
    order_id: Number(o.order_id),
    symbol: o.symbol || execSymbol,
    client_id: o.client_id,
    role: o.role || 'ORD',
    order_type: o.order_type,
    limit_price: o.limit_price != null ? Number(o.limit_price) : null,
    stop_price: o.stop_price != null ? Number(o.stop_price) : null,
  };
}

function pruneUndoStack(sym) {
  const st = orderUndoStacks.get(sym);
  if (!st || !st.length) return [];
  const kept = st.filter((entry) => entry.items.some((it) => isOrderStillOpen(it.order_id)));
  orderUndoStacks.set(sym, kept);
  return kept;
}

function syncUndoBtn() {
  const btn = el('undoOrderBtn');
  if (!btn) return;
  const st = pruneUndoStack(execSymbol);
  if (st.length) {
    const top = st[st.length - 1];
    btn.disabled = false;
    btn.classList.add('has-undo');
    btn.title = `Undo: ${top.label} (${st.length} saved · Cmd/Ctrl+Z)`;
  } else {
    btn.disabled = true;
    btn.classList.remove('has-undo');
    btn.title = 'Undo last stop/target/order move (Cmd/Ctrl+Z)';
  }
}

function pushOrderUndo(sym, label, prevItems) {
  if (!prevItems || !prevItems.length) return;
  const st = orderUndoStacks.get(sym) || [];
  st.push({ label, items: prevItems, ts: Date.now() });
  while (st.length > MAX_ORDER_UNDO) st.shift();
  orderUndoStacks.set(sym, st);
  syncUndoBtn();
}

async function undoLastOrderMove() {
  const st = orderUndoStacks.get(execSymbol) || [];
  let entry = null;
  while (st.length) {
    const cand = st.pop();
    const alive = cand.items.filter((it) => isOrderStillOpen(it.order_id));
    if (alive.length) {
      entry = { ...cand, items: alive };
      break;
    }
  }
  orderUndoStacks.set(execSymbol, st);
  syncUndoBtn();
  if (!entry) {
    showToast('Nothing to undo — order already filled or cancelled', 'warn');
    return;
  }
  const modifications = entry.items.map((it) => {
    const cur = ordersMap.get(it.order_id);
    const mod = { order_id: it.order_id, symbol: it.symbol || execSymbol, client_id: it.client_id };
    if (cur && cur.order_type !== it.order_type) mod.new_order_type = it.order_type;
    if (it.order_type === 'STP' && it.stop_price != null) {
      mod.new_stop_price = it.stop_price;
    } else if (it.order_type === 'STP LMT') {
      if (it.limit_price != null) mod.new_price = it.limit_price;
      if (it.stop_price != null) mod.new_stop_price = it.stop_price;
    } else if (it.limit_price != null) {
      mod.new_price = it.limit_price;
    }
    return mod;
  });
  const res = await apiPost('/api/order/modify-batch', { modifications });
  if (res && res.orders && res.orders.length) {
    for (const o of res.orders) ordersMap.set(o.order_id, o);
    syncOrdersToViews();
    showToast(`Undone: ${entry.label}`, 'ok');
  }
  if (!res || (res.errors && res.errors.length)) {
    const sync = await apiPost('/api/orders/sync', {});
    if (sync && sync.orders) {
      ordersMap.clear();
      for (const o of sync.orders) ordersMap.set(o.order_id, o);
      syncOrdersToViews();
    }
  }
}

async function modifyOrdersBatch(orders, newPrice) {
  const prevItems = orders.map(snapshotOrderForUndo);
  const prevPx0 = prevItems.length
    ? (prevItems[0].order_type === 'STP' ? prevItems[0].stop_price : (prevItems[0].limit_price ?? prevItems[0].stop_price))
    : null;
  const modifications = orders.map((o) => {
    const item = { order_id: o.order_id, symbol: execSymbol, client_id: o.client_id };
    if (o.order_type === 'STP') item.new_stop_price = newPrice;
    else if (o.order_type === 'STP LMT') { item.new_price = newPrice; item.new_stop_price = newPrice; }
    else item.new_price = newPrice;
    return item;
  });
  const res = await apiPost('/api/order/modify-batch', { modifications });
  if (res && res.orders && res.orders.length) {
    for (const o of res.orders) ordersMap.set(o.order_id, o);
    const roleTag = orders.length > 1 ? orders.map((o) => o.role).join('+') : orders[0].role;
    const prevTxt = prevPx0 != null ? Number(prevPx0).toFixed(viewport.decimals) : 'prev';
    pushOrderUndo(execSymbol, `${roleTag} → ${prevTxt}`, prevItems);
    syncOrdersToViews();
    showToast(
      `Moved ${roleTag} → ${Number(newPrice).toFixed(viewport.decimals)}`,
      'ok',
      { label: 'Undo', onClick: undoLastOrderMove },
    );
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
    const calc = perUnitRisk > 0 ? Math.floor((riskDollarsCfg / perUnitRisk) + 1e-9) : 0;
    qtyCapped = calc > maxQ;
    qty = Math.min(maxQ, Math.max(0, calc));
  } else {
    qty = Math.max(1, fixedQty);
  }
  const effectiveSplit = Boolean(split) && qty >= 2;
  const overBudget = sizingMode === 'risk' && qty < 1;
  const splitDowngraded = sizingMode === 'risk' && Boolean(split) && qty === 1;
  return {
    qty,
    qtyCapped,
    capReason,
    perUnitRisk,
    effectiveSplit,
    overBudget,
    splitDowngraded,
    riskBudget: riskDollarsCfg,
    notional: effEntry > 0 ? qty * effEntry * mult : 0,
    riskDollars: stopDist * qty * mult,
    stopTicks: Math.round(stopDist / mt),
    stopPts: stopDist,
    sizingMode,
  };
}

function smallerExecSuggestion(sym) {
  const s = String(sym || '').toUpperCase();
  if (s === 'NQ' || s === 'MNQ') return 'NNQ';
  if (s === 'ES' || s === 'MES') return 'NES';
  if (s === 'GC' || s === 'MGC') return '1OZ';
  if (s === 'SI') return 'SIL / SIC';
  return '';
}

function recalcPreview(p, changedField = '') {
  if (!p) return;
  const mt = execSpec.min_tick || currentSpec.min_tick || 0.25;
  const mult = execSpec.multiplier || 1.0;
  const dec = execSpec.price_decimals ?? viewport.decimals;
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
    p.effective_split = sizing.effectiveSplit;
    p.over_budget = sizing.overBudget;
    p.split_downgraded = sizing.splitDowngraded;
    p.risk_budget = sizing.riskBudget;
    p.per_unit_risk = sizing.perUnitRisk;
    p.qty_capped = sizing.qtyCapped;
    p.cap_reason = sizing.capReason;
    p.notional = sizing.notional;
    p.risk_dollars = sizing.riskDollars;
    p.reward1_dollars = Math.abs((p.tp1_price ?? refEntry) - refEntry) * p.qty * mult;
    p.reward2_dollars = Math.abs((p.tp2_price ?? refEntry) - refEntry) * p.qty * mult;
    p.stop_ticks = sizing.stopTicks;
    p.stop_pts = sizing.stopPts;
  } else {
    p.qty = Math.max(1, Number(el('fixedQtyInput').value) || 1);
    p.effective_split = false;
    p.over_budget = false;
    p.split_downgraded = false;
    p.risk_budget = 0;
    p.per_unit_risk = 0;
    p.qty_capped = false;
    p.cap_reason = '';
    p.notional = refEntry > 0 ? p.qty * refEntry * mult : 0;
    p.risk_dollars = 0;
  }

  heatmap.preview = p;
  markDirty(true);
  dom.preview = p;

  // Render floating Preview Order Ticket HUD
  const hud = el('previewHud');
  hud.classList.remove('hidden');
  const proxySuffix = execSymbol !== currentSymbol ? ` (via ${currentSymbol})` : '';
  el('prevTitle').textContent = `${p.action} ${p.qty} ${execSymbol} · ${formatOrderTypeTag(p.order_type, p.action)}${proxySuffix}`;
  el('prevTitle').style.color = p.over_budget ? '#f87171' : (isBuy ? '#4ade80' : '#f87171');
  const prevOtSel = el('prevOrderTypeSelect');
  if (prevOtSel) {
    const mktOpt = prevOtSel.querySelector('option[value="MKT"]');
    if (mktOpt) mktOpt.textContent = isBuy ? 'Market (Lift)' : 'Market (Hit)';
    prevOtSel.value = p.order_type || 'LMT';
  }
  const tpTarget = p.effective_split ? p.tp2_price : p.tp1_price;
  const rr = (p.attach_bracket && p.stop_price != null && tpTarget != null && Math.abs(refEntry - p.stop_price) > 0)
    ? (Math.abs(tpTarget - refEntry) / Math.abs(refEntry - p.stop_price)).toFixed(2)
    : '—';
  el('prevRR').textContent = p.attach_bracket ? `R:R ${rr}` : 'NAKED';

  const modeTag = el('sizingModeSelect').value === 'risk' ? '$ Risk' : 'Fixed';
  const perCtTag = p.attach_bracket && p.per_unit_risk > 0 ? ` ($${p.per_unit_risk.toFixed(2)}/ct)` : '';
  const capTag = p.qty_capped ? ` (${p.cap_reason || 'max cap'})` : '';
  const qtyLabel = p.over_budget
    ? `<span style="color:#f87171">0 — 1 ct costs $${p.per_unit_risk.toFixed(2)} &gt; $${Number(p.risk_budget || 0).toFixed(0)} budget</span>`
    : `${p.qty}${capTag}${perCtTag} (${modeTag})`;
  const notionalStr = p.notional > 0 ? `$${Math.round(p.notional).toLocaleString()}${p.qty_capped && p.cap_reason === 'notional cap' ? ' (cap)' : ''}` : '—';
  const rows = [
    ['Type', formatOrderTypeLong(p.order_type, p.action)],
    ['Entry', p.order_type === 'MKT' ? `MKT (~${refEntry.toFixed(dec)})` : refEntry.toFixed(dec)],
    ['Units / Qty', qtyLabel],
    ['Notional', notionalStr],
  ];
  if (p.over_budget) {
    const smaller = smallerExecSuggestion(execSymbol);
    const hint = smaller
      ? `Switch Exec → ${smaller}, tighten SL, raise $R, or use Fixed Qty`
      : 'Tighten SL, raise $R, or use Fixed Qty';
    rows.push(['Action', `<span style="color:#f87171">${hint}</span>`]);
  }
  if (p.attach_bracket) {
    rows.push(['Stop-Loss', `${p.stop_price.toFixed(dec)} (${Number(p.stop_pts || 0).toFixed(dec)} pts · -$${p.risk_dollars.toFixed(0)})`]);
    if (p.effective_split) {
      rows.push(['TP1 (50%)', `${p.tp1_price.toFixed(dec)} (+$${(p.reward1_dollars * 0.5).toFixed(0)})`]);
      rows.push(['TP2 (50%)', `${p.tp2_price.toFixed(dec)} (+$${(p.reward2_dollars * 0.5).toFixed(0)})`]);
      rows.push(['Auto-BE on TP1', el('autoBeChk').checked ? 'ON' : 'OFF']);
    } else if (p.split_downgraded) {
      rows.push(['TP (100% · 1 ct, no split)', `${p.tp1_price.toFixed(dec)} (+$${p.reward1_dollars.toFixed(0)})`]);
    } else {
      rows.push(['TP (100%)', `${p.tp1_price.toFixed(dec)} (+$${p.reward1_dollars.toFixed(0)})`]);
    }
  }
  el('prevDetails').innerHTML = rows.map(([k, v]) => `<span style="color:var(--text-muted)">${k}</span><span style="text-align:right;font-weight:700">${v}</span>`).join('');

  const sendBtn = el('prevSendBtn');
  if (sendBtn) {
    sendBtn.disabled = Boolean(p.over_budget);
    sendBtn.textContent = p.over_budget ? `✕ Risk > $${Number(p.risk_budget || 0).toFixed(0)}` : '✓ SEND [Enter]';
  }

  // Mirror into bottom staging panel
  el('stageAction').value = p.action;
  el('stageQty').value = p.qty;
  el('stageEntryType').value = p.order_type;
  el('stageEntry').value = p.order_type === 'MKT' ? '' : refEntry;
  el('stageStop').value = p.attach_bracket ? p.stop_price : '';
  el('stageTp1').value = p.attach_bracket ? p.tp1_price : '';
  el('stageTp2').value = p.attach_bracket && p.effective_split ? p.tp2_price : '';
  el('stagingTitle').textContent = `PREVIEW: ${p.action} ${p.qty} ${execSymbol}${proxySuffix}`;
  el('stagingRiskBadge').textContent = p.over_budget
    ? `Over $${Number(p.risk_budget || 0).toFixed(0)} budget`
    : (p.attach_bracket ? `$${p.risk_dollars.toFixed(0)} risk` : 'No SL');
  el('stageSubmitBtn').disabled = Boolean(p.over_budget);
}

function openPreview(spec) {
  const isBuy = spec.action === 'BUY';
  const stopDist = getStopPtsDist();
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
  markDirty(true);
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
  if (p.over_budget || p.qty < 1) {
    const smaller = smallerExecSuggestion(execSymbol);
    showToast(
      `Blocked: 1 ${execSymbol} costs $${Number(p.per_unit_risk || 0).toFixed(2)} > $${Number(p.risk_budget || 0).toFixed(0)} budget${smaller ? ` (switch Exec → ${smaller})` : ''}`,
      'err',
    );
    return;
  }
  if (p.attach_bracket) {
    const useSplit = Boolean(p.effective_split);
    const res = await apiPost('/api/order/bracket', {
      symbol: execSymbol,
      action: p.action,
      qty: p.qty,
      entry_type: p.order_type,
      entry_price: p.order_type === 'MKT' ? null : p.entry_price,
      stop_price: p.stop_price,
      tp1_price: p.tp1_price,
      tp2_price: useSplit ? p.tp2_price : null,
      split_bracket: useSplit,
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
  onDirty: (imm) => markDirty(Boolean(imm)),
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
  onPanOffsetChange: (off) => {
    const jb = el('jumpLiveBtn');
    if (jb) jb.classList.toggle('hidden', off < 2);
  },
  onZonePicked: (px) => {
    if (el('zonesDialog')) {
      el('zLowInput').value = Number(px).toFixed(viewport.decimals);
      el('zHighInput').value = '';
      if (!el('zLabelInput').value.trim()) el('zLabelInput').value = `Level ${Number(px).toFixed(viewport.decimals)}`;
      el('zonesDialog').showModal();
      showToast(`Picked ${Number(px).toFixed(viewport.decimals)} — click + Add to save zone`, 'ok');
    }
  },
});

const dom = new DomLadder(el('domCanvas'), viewport, {
  onDirty: (imm) => markDirty(Boolean(imm)),
  onPlaceOrder: async (spec) => {
    if (el('execModeSelect').value === '2step') {
      openPreview(spec);
      return;
    }
    const autoBracket = el('autoBracketChk').checked;
    const sizingMode = el('sizingModeSelect').value;
    const fixedQty = Number(el('fixedQtyInput').value) || 1;
    const execMt = execSpec.min_tick || viewport.minTick;
    const execDec = execSpec.price_decimals ?? viewport.decimals;
    const snapExec = (v) => Number((Math.round(Number(v) / execMt) * execMt).toFixed(execDec));
    const px = snapExec(spec.limit_price ?? spec.stop_price);

    if (autoBracket) {
      const isBuy = spec.action === 'BUY';
      const stopDist = getStopPtsDist();
      const stopPx = snapExec(isBuy ? px - stopDist : px + stopDist);
      let reqQty = sizingMode === 'fixed' ? fixedQty : null;
      let reqSplit = el('splitBracketChk').checked;
      if (sizingMode === 'risk') {
        const sz = computePreviewSizing(stopDist, reqSplit, px);
        if (sz.overBudget) {
          const smaller = smallerExecSuggestion(execSymbol);
          showToast(
            `Blocked: 1 ${execSymbol} costs $${sz.perUnitRisk.toFixed(2)} > $${sz.riskBudget.toFixed(0)} budget${smaller ? ` (switch Exec → ${smaller})` : ''}`,
            'err',
          );
          return;
        }
        reqQty = sz.qty;
        reqSplit = sz.effectiveSplit;
      }
      const res = await apiPost('/api/order/bracket', {
        symbol: execSymbol,
        action: spec.action,
        qty: reqQty,
        entry_type: spec.order_type,
        entry_price: px,
        stop_price: stopPx,
        stop_pts: stopDist,
        split_bracket: reqSplit,
        tif: getEffectiveTif(),
        adaptive: el('adaptiveSelect').value,
        override_fat_finger: getEffectiveOverrideFar(),
      });
      if (res && res.orders) {
        for (const o of res.orders) ordersMap.set(o.order_id, o);
        syncOrdersToViews();
        showToast(`${spec.action} ${execSymbol} bracket (${res.orders.length} legs) @ ${Number(px).toFixed(execDec)}`, 'ok');
      }
      return;
    }

    const res = await apiPost('/api/order/place', {
      symbol: execSymbol,
      action: spec.action,
      order_type: spec.order_type,
      qty: fixedQty,
      limit_price: spec.limit_price != null ? px : null,
      stop_price: spec.stop_price != null ? px : null,
      tif: getEffectiveTif(),
      adaptive: el('adaptiveSelect').value,
      override_fat_finger: getEffectiveOverrideFar(),
    });
    if (res && res.order) {
      ordersMap.set(res.order.order_id, res.order);
      syncOrdersToViews();
      showToast(`${spec.action} ${fixedQty} ${execSymbol} ${spec.order_type} @ ${Number(px).toFixed(execDec)}`, 'ok');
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
let pendingBackfillTrades = [];

worker.onmessage = (ev) => {
  const msg = ev.data;
  if (!msg) return;
  workerInFlight = Math.max(0, workerInFlight - 1);
  if (msg.type === 'batch_result') {
    heatmap.pushColumns(msg.columns);
    if (pendingBackfillTrades.length) {
      heatmap.pushTrades(pendingBackfillTrades, true);
      pendingBackfillTrades = [];
    }
    markDirty(true);
  } else if (msg.type === 'column_result') {
    heatmap.pushColumns([msg]);
    markDirty();
  }
  if (pendingWorkerMsg && !document.hidden && workerInFlight < 2) {
    const next = pendingWorkerMsg;
    pendingWorkerMsg = null;
    dispatchWorkerColumn(next);
  }
};

let sessionTotalVol = 0;

function fmtSignedUsd(val) {
  const n = Number(val || 0);
  return `${n >= 0 ? '+' : '-'}$${Math.abs(n).toFixed(2)}`;
}

function computeOrderRowPnl(o, allOrders) {
  const px = o.order_type === 'STP' ? o.stop_price : (o.limit_price || o.stop_price);
  if (!(px > 0)) return null;
  const role = String(o.role || '').toUpperCase();
  const pos = positionsMap.get(execSymbol);
  const hasPos = Boolean(pos && pos.qty !== 0 && pos.avg_cost > 0);
  const isExit = role.startsWith('SL') || role.startsWith('TP')
    || (hasPos && ((pos.qty > 0 && o.action === 'SELL') || (pos.qty < 0 && o.action === 'BUY')));
  if (!isExit) return null;
  let ref = 0;
  let dir = 0;
  if (hasPos) {
    ref = Number(pos.avg_cost);
    dir = pos.qty > 0 ? 1 : -1;
  } else {
    const entry = (o.parent_id && allOrders.find((x) => x.order_id === o.parent_id))
      || allOrders.find((x) => String(x.role || '').toUpperCase() === 'ENTRY');
    if (!entry) return null;
    ref = Number(entry.limit_price || entry.stop_price || 0);
    dir = entry.action === 'BUY' ? 1 : -1;
  }
  if (!(ref > 0) || !dir) return null;
  const mult = Number(execSpec.multiplier || 1.0);
  const pnl = (Number(px) - ref) * dir * Number(o.qty || 0) * mult;
  return { pnl, text: fmtSignedUsd(pnl) };
}

function refreshLivePositionPnl(lastPx) {
  const pos = positionsMap.get(execSymbol);
  if (!pos || pos.qty === 0 || !(pos.avg_cost > 0) || !(lastPx > 0)) return;
  pos.market_price = lastPx;
  pos.unrealized_pnl = (lastPx - Number(pos.avg_cost)) * Number(pos.qty) * Number(execSpec.multiplier || 1.0);
  heatmap.position = pos;
  const u = Number(pos.unrealized_pnl || 0);
  const r = Number(pos.realized_pnl || 0);
  const uCol = u > 0.005 ? '#4ade80' : (u < -0.005 ? '#f87171' : '#e2e8f0');
  el('pnlText').innerHTML = `Open P&L: <span style="color:${uCol};font-weight:700">${fmtSignedUsd(u)}</span> | rPnL: ${fmtSignedUsd(r)}`;
}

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
    const px = o.order_type === 'STP' ? o.stop_price : (o.limit_price || o.stop_price);
    const row = document.createElement('div');
    row.className = 'order-item';
    const actColor = o.action === 'BUY' ? '#4ade80' : '#f87171';
    const isHold = o.status === 'ValidationError' || o.status === 'ApiPending';
    const holdBadge = isHold ? ' <span style="color:#fbbf24;font-weight:700" title="TWS is holding this order — check API Precautions / Bypass">HOLD</span>' : '';
    const choices = orderTypeChoicesForRole(o.role);
    const optsHtml = choices.map((t) => {
      const lbl = t === 'MKT' ? (o.action === 'BUY' ? 'Lift' : 'Hit') : t;
      return `<option value="${t}"${t === o.order_type ? ' selected' : ''}>${lbl}</option>`;
    }).join('');
    const pnlInfo = computeOrderRowPnl(o, activeOrders);
    const pnlCol = pnlInfo ? (pnlInfo.pnl > 0.005 ? '#4ade80' : (pnlInfo.pnl < -0.005 ? '#f87171' : '#cbd5e1')) : '#64748b';
    const pnlHtml = pnlInfo
      ? `<span style="color:${pnlCol};font-weight:700;text-align:right" title="Projected P/L at this order price">${pnlInfo.text}</span>`
      : `<span style="color:#64748b;text-align:right">—</span>`;
    row.innerHTML = `
      <span style="color:#94a3b8">${o.role}</span>
      <span style="color:${actColor};font-weight:700">${o.action}</span>
      <span>${o.qty}</span>
      <select class="order-type-sel" data-oid="${o.order_id}" aria-label="Order type for #${o.order_id}" title="Change order type">${optsHtml}</select>
      <span>${px != null ? Number(px).toFixed(viewport.decimals) : 'MKT'}${holdBadge}</span>
      ${pnlHtml}
      <button type="button" title="Cancel #${o.order_id}" style="padding:0 5px;font-size:10px;">×</button>
    `;
    const typeSel = row.querySelector('select.order-type-sel');
    typeSel.addEventListener('change', async () => {
      const prevSnap = snapshotOrderForUndo(o);
      const prevType = o.order_type;
      const nextType = typeSel.value;
      if (nextType === prevType) return;
      const res = await apiPost('/api/order/modify', {
        order_id: o.order_id,
        symbol: execSymbol,
        new_order_type: nextType,
        client_id: o.client_id,
      });
      if (res && res.order) {
        ordersMap.set(res.order.order_id, res.order);
        pushOrderUndo(execSymbol, `#${o.order_id} type → ${prevType}`, [prevSnap]);
        syncOrdersToViews();
        showToast(
          `Order #${o.order_id} type → ${formatOrderTypeTag(nextType, o.action)}`,
          'ok',
          { label: 'Undo', onClick: undoLastOrderMove },
        );
      } else {
        typeSel.value = prevType;
      }
    });
    row.querySelector('button').addEventListener('click', async () => {
      const res = await apiPost('/api/order/cancel', { order_id: o.order_id, client_id: o.client_id });
      if (res) showToast(`Cancelled #${o.order_id}`, 'ok');
    });
    list.appendChild(row);
  }
}

function syncOrdersToViews() {
  const arr = [...ordersMap.values()].filter((o) => o.symbol === execSymbol && ACTIVE_ORDER_STATUSES.includes(o.status));
  heatmap.orders = arr;
  dom.orders = arr;
  renderOrdersCard(arr);
  syncUndoBtn();
  markDirty(true);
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
  const uCol = u > 0.005 ? '#4ade80' : (u < -0.005 ? '#f87171' : '#e2e8f0');
  el('pnlText').innerHTML = `Open P&L: <span style="color:${uCol};font-weight:700">${fmtSignedUsd(u)}</span> | rPnL: ${fmtSignedUsd(r)}`;
  renderOrdersCard(heatmap.orders || []);
  markDirty();
}

function updateHealthPills(h) {
  if (!h) return;
  const src = String(h.active_data_source || 'sim').toUpperCase();
  const exe = String(h.active_exec_target || 'sim').toUpperCase();
  el('dataSrcPill').textContent = `D: ${src}`;
  el('dataSrcPill').className = `pill ${src === 'IBKR' || src === 'SCHWAB' ? 'ok' : ''}`;
  el('execTargetPill').textContent = `E: ${exe}`;
  el('execTargetPill').className = `pill ${exe === 'IBKR' ? 'ok' : ''}`;

  const slots = (h.ibkr_data && h.ibkr_data.slots) || { depth_used: 0, max_depth_slots: 3, tbt_used: 0, max_tbt_slots: 5, pinned_symbols: [] };
  const pinned = Array.isArray(slots.pinned_symbols) ? slots.pinned_symbols : [];
  el('slotPill').textContent = `L2 ${slots.depth_used}/${slots.max_depth_slots}·TBT ${slots.tbt_used}/${slots.max_tbt_slots}${pinned.length ? ` 🔒${pinned.join(',')}` : ''}`;
  el('slotPill').title = pinned.length
    ? `IBKR Level 2 / Tick-by-Tick slot usage · Pinned by recording: ${pinned.join(', ')}`
    : 'IBKR Level 2 / Tick-by-Tick slot usage';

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
      default_stop_pts: Number(h.risk.default_stop_pts) || riskConfig.default_stop_pts || 0,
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
  const recSyms = (h.recorder && Array.isArray(h.recorder.recorded_symbols)) ? h.recorder.recorded_symbols : [];
  el('recordBtn').classList.toggle('btn-active', recording);
  el('recordBtn').textContent = recording
    ? (recSyms.length ? `⏹ Rec (${recSyms.join(',')})` : '⏹ Rec')
    : '● Rec';
  el('recordBtn').title = recording
    ? `Recording ${recSyms.join(', ') || 'active'} (pinned L2 slot — safe to view other tickers in + Tab)`
    : 'Toggle Parquet L2+Tick Session Recording (pins current symbol L2 slot)';

  if (h.risk && h.risk.auto_breakeven_on_tp1 !== undefined) {
    el('autoBeChk').checked = Boolean(h.risk.auto_breakeven_on_tp1);
  }
}

function playZoneChime(kind, bias) {
  if (!soundEnabled) return;
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    if (!audioCtx) audioCtx = new AudioCtx();
    if (audioCtx.state === 'suspended' && audioCtx.resume) {
      audioCtx.resume().catch(() => {});
    }
    const now = audioCtx.currentTime;
    const playTone = (freq, startOffset, dur, wave, peakGain) => {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = wave;
      osc.frequency.setValueAtTime(freq, now + startOffset);
      gain.gain.setValueAtTime(0.0001, now + startOffset);
      gain.gain.linearRampToValueAtTime(peakGain, now + startOffset + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + startOffset + dur);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(now + startOffset);
      osc.stop(now + startOffset + dur + 0.01);
    };
    if (kind === 'CLIMAX_REVERSAL' && bias === 'bull') {
      playTone(523.25, 0.0, 0.09, 'triangle', 0.08);
      playTone(659.25, 0.08, 0.09, 'triangle', 0.08);
      playTone(783.99, 0.16, 0.16, 'triangle', 0.085);
    } else if (kind === 'CLIMAX_REVERSAL' && bias === 'bear') {
      playTone(783.99, 0.0, 0.09, 'triangle', 0.08);
      playTone(659.25, 0.08, 0.09, 'triangle', 0.08);
      playTone(523.25, 0.16, 0.16, 'triangle', 0.085);
    } else if (kind === 'DELTA_EXTREME' && bias === 'bull') {
      playTone(587.33, 0.0, 0.09, 'sine', 0.07);
      playTone(880.0, 0.08, 0.14, 'sine', 0.075);
    } else if (kind === 'DELTA_EXTREME' && bias === 'bear') {
      playTone(783.99, 0.0, 0.09, 'sine', 0.07);
      playTone(493.88, 0.08, 0.15, 'sine', 0.075);
    } else if (kind === 'ZONE_ENTRY') {
      // Gentle two-note ping on entering a zone
      playTone(587.33, 0.0, 0.08, 'sine', 0.065);
      playTone(783.99, 0.07, 0.11, 'sine', 0.055);
    } else if (kind === 'ZONE_REACTION' && bias === 'bull') {
      // Bright ascending triad on bullish defense / breakout
      playTone(659.25, 0.0, 0.08, 'triangle', 0.07);
      playTone(880.0, 0.075, 0.085, 'triangle', 0.07);
      playTone(1046.5, 0.155, 0.13, 'triangle', 0.075);
    } else if (kind === 'ZONE_REACTION' && bias === 'bear') {
      // Firm descending two-tone on bearish rejection / breakdown
      playTone(622.25, 0.0, 0.10, 'triangle', 0.075);
      playTone(440.0, 0.10, 0.15, 'triangle', 0.07);
    } else {
      playTone(740.0, 0.0, 0.10, 'sine', 0.06);
    }
  } catch { /* ignore autoplay restrictions or headless audio errors */ }
}

function syncSoundBtn() {
  const btn = el('soundToggleBtn');
  if (!btn) return;
  btn.textContent = soundEnabled ? '🔔' : '🔕';
  btn.classList.toggle('btn-active', soundEnabled);
  btn.title = soundEnabled
    ? 'Important sound alerts ON — chimes on Confirmed Reversals (futures) & strong Zone Reactions (not thin books)'
    : 'Important sound alerts MUTED — click to enable chimes for Confirmed Reversals & strong Zone Reactions';
}

function renderSignalTape() {
  const list = el('signalList');
  const edgeBadge = el('edgeAlertBadge');
  const badge = el('zoneAlertBadge');
  const tabEdge = el('sigTabEdge');
  const tabAll = el('sigTabAll');
  const tabZones = el('sigTabZones');
  const clearBtn = el('clearZoneAlertsBtn');
  if (edgeBadge) edgeBadge.textContent = String(edgeEvents.length);
  if (badge) badge.textContent = String(zoneAlertHistory.length);
  if (tabEdge) {
    tabEdge.classList.toggle('active', signalTab === 'edge');
    tabEdge.classList.toggle('has-unread', unreadEdgeAlerts > 0 && signalTab !== 'edge');
    tabEdge.setAttribute('aria-selected', signalTab === 'edge' ? 'true' : 'false');
  }
  if (tabAll) {
    tabAll.classList.toggle('active', signalTab === 'all');
    tabAll.setAttribute('aria-selected', signalTab === 'all' ? 'true' : 'false');
  }
  if (tabZones) {
    tabZones.classList.toggle('active', signalTab === 'zones');
    tabZones.classList.toggle('has-unread', unreadZoneAlerts > 0 && signalTab !== 'zones');
    tabZones.setAttribute('aria-selected', signalTab === 'zones' ? 'true' : 'false');
  }
  if (clearBtn) {
    clearBtn.classList.toggle('hidden', !(signalTab === 'zones' && zoneAlertHistory.length > 0));
  }

  const sourceArr = signalTab === 'edge'
    ? edgeEvents
    : (signalTab === 'zones' ? zoneAlertHistory : recentEvents);
  const maxRows = signalTab === 'zones' ? 100 : (signalTab === 'edge' ? 60 : 30);
  el('eventCountLabel').textContent = signalTab === 'edge'
    ? `${edgeEvents.length} key`
    : (signalTab === 'zones'
      ? `${zoneAlertHistory.length} zone alert${zoneAlertHistory.length === 1 ? '' : 's'}`
      : `${recentEvents.length} events`);

  list.innerHTML = '';
  if (signalTab === 'edge') {
    const banner = document.createElement('div');
    const isFut = Boolean(currentSpec && currentSpec.is_future);
    banner.className = `edge-banner${isFut ? '' : ' warn'}`;
    banner.innerHTML = isFut
      ? '<strong>NQ RTH Focus (9:30–16:00 ET):</strong> Reversals (<strong>20–25pt SL</strong>) · Strong/Weak Tape &amp; Imbal (<strong>10–15pt SL</strong>) · <strong>⚠ Thin Book</strong> = skip fade.'
      : `<strong>Stock Note (${currentSymbol}):</strong> Most volume prints off-exchange — Bookmap signals on stocks are <strong>not proven</strong> yet. Thin-book warnings still show as context.`;
    list.appendChild(banner);
  }

  if (!sourceArr.length) {
    const empty = document.createElement('div');
    empty.className = 'signal-empty';
    empty.textContent = signalTab === 'edge'
      ? 'Waiting for high-edge signals (Confirmed Reversals, Strong/Weak Tape, Stacked Imbalance, Absorption, or Thin-Book Zone Warnings)…'
      : (signalTab === 'zones'
        ? `No zone entry or reaction alerts fired yet for ${currentSymbol}.`
        : 'Waiting for order-flow signals…');
    list.appendChild(empty);
    return;
  }

  for (let i = sourceArr.length - 1; i >= Math.max(0, sourceArr.length - maxRows); i--) {
    const ev = sourceArr[i];
    const row = document.createElement('div');
    const desc = describeEvent(ev);
    const d = new Date(Number(ev.ts_ns) / 1e6);
    const tstr = d.toTimeString().slice(0, 8);
    const cls = ev.bias === 'bull' ? 'sig-bull' : (ev.bias === 'bear' ? 'sig-bear' : 'sig-neutral');
    row.title = `${desc.title}: ${desc.meaning} (${ev.summary})`;

    if (signalTab === 'edge') {
      const tier = desc.edgeTier || 'edge';
      row.className = `signal-row edge-row tier-${tier}`;
      const hintCls = tier === 'warn' ? 'warn' : (tier === 'watch' ? 'watch' : 'edge');
      const hintTxt = desc.edgeHint || 'Key Signal';
      const actionHtml = ev.synthetic
        ? `<span class="edge-guard-tag">${tier === 'warn' ? 'SKIP' : 'INFO'}</span>`
        : '<button type="button" style="padding:1px 6px;font-size:10px;">Stage</button>';
      row.innerHTML = `
        <span style="color:var(--text-muted)">${tstr}</span>
        <span class="${cls}">${tier === 'warn' ? '⚠ ' : ''}${desc.shortLabel}</span>
        <span class="edge-hint-pill ${hintCls}">${hintTxt}</span>
        <span>${Number(ev.price || 0).toFixed(viewport.decimals)}${ev.level_context ? ` ${ev.level_context}` : ''}</span>
        <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${ev.summary}</span>
        ${actionHtml}
      `;
      if (!ev.synthetic) {
        row.querySelector('button').addEventListener('click', () => stageFromEvent(ev.id));
      }
    } else {
      const extraCls = ev.event_type === 'ZONE_ENTRY'
        ? ' zone-entry'
        : (ev.event_type === 'ZONE_REACTION' ? ` zone-reaction ${ev.bias || 'neutral'}` : '');
      row.className = `signal-row${extraCls}`;
      row.innerHTML = `
        <span style="color:var(--text-muted)">${tstr}</span>
        <span class="${cls}">${desc.shortLabel}</span>
        <span>${ev.score}</span>
        <span>${Number(ev.price).toFixed(viewport.decimals)}${ev.level_context ? ` ${ev.level_context}` : ''}</span>
        <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${ev.summary}</span>
        <button type="button" style="padding:1px 6px;font-size:10px;">Stage</button>
      `;
      row.querySelector('button').addEventListener('click', () => stageFromEvent(ev.id));
    }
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
  if (pill && tape) {
    const pps = Number(tape.prints_per_sec || 0);
    const sz = Number(tape.speed_z || 0);
    pill.textContent = `${pps.toFixed(0)}p/s`;
    pill.className = `pill ${sz >= 2.5 ? 'warn' : ''}`;
    pill.title = `${pps.toFixed(1)} prints/sec · ${Math.round(tape.vol_per_sec || 0)} vol/sec (${sz >= 0 ? '+' : ''}${sz.toFixed(1)}σ)`;
  }
  const regEl = el('tapeRegimePill');
  if (regEl && tape) {
    const reg = String(tape.tape_regime || 'NEUTRAL').toUpperCase();
    if (reg === 'STRONG') {
      regEl.textContent = "▲ STRONG TAPE · DON'T SHORT (15pt SL)";
      regEl.className = 'tape-regime strong';
      regEl.title = `Strong buying momentum + stacked bids — go with it (10–15pt SL) or avoid shorting. ${tape.tape_regime_detail || ''}`;
    } else if (reg === 'WEAK') {
      regEl.textContent = "▼ WEAK TAPE · DON'T LONG (15pt SL)";
      regEl.className = 'tape-regime weak';
      regEl.title = `Strong selling momentum + stacked asks — go with it (10–15pt SL) or avoid buying. ${tape.tape_regime_detail || ''}`;
    } else {
      regEl.textContent = '';
      regEl.className = 'tape-regime hidden';
    }
    const nowMs = Date.now();
    if (
      (reg === 'STRONG' || reg === 'WEAK')
      && currentSpec && currentSpec.is_future
      && (reg !== lastLoggedTapeRegime || nowMs - lastLoggedTapeTs > 60000)
    ) {
      lastLoggedTapeRegime = reg;
      lastLoggedTapeTs = nowMs;
      const isStrong = reg === 'STRONG';
      pushEdgeEvent({
        id: `tape_${nowMs}`,
        ts_ns: nowMs * 1e6,
        symbol: currentSymbol,
        event_type: 'TAPE_REGIME',
        price: Number(viewport.anchorPrice || 0),
        score: 90,
        bias: isStrong ? 'bull' : 'bear',
        level_context: '',
        synthetic: true,
        summary: isStrong
          ? 'Fast buying + stacked bids — go with it (10–15pt SL), do not short'
          : 'Fast selling + stacked asks — go with it (10–15pt SL), do not buy',
      });
      if (!document.hidden) renderSignalTape();
    } else if (reg === 'NEUTRAL') {
      lastLoggedTapeRegime = 'NEUTRAL';
    }
  }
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
  document.title = `BM 8798 · ${currentSymbol}`;
  if (showNewTabNotice) {
    showNewTabNotice = false;
    showToast('Independent tab ready — switch to any ticker without disturbing other tabs or recordings', 'ok');
  }
  currentSpec = st.instrument || currentSpec;
  execSymbol = st.exec_symbol || currentSymbol;
  execSpec = st.exec_instrument || currentSpec;
  heatmap.execMultiplier = Number(execSpec.multiplier || 1.0);
  syncExecChoices(st.exec_choices);
  heatmap.blockThreshold = Number(currentSpec.block_threshold || 50);
  updateTapeSpeedPill(st.tape);
  const nowIsFuture = Boolean(currentSpec.is_future);
  const nowFam = symbolFamily(currentSymbol);
  if (nowIsFuture !== lastAssetIsFuture || nowFam !== lastSymbolFamily) {
    lastAssetIsFuture = nowIsFuture;
    lastSymbolFamily = nowFam;
    el('stopPtsInput').value = String(defaultStopPtsForSpec(currentSpec));
  }
  viewport.minTick = currentSpec.min_tick || 0.25;
  viewport.decimals = currentSpec.price_decimals || 2;
  viewport.groupTicks = st.group_ticks || 1;
  el('groupTicksSelect').value = String(viewport.groupTicks);
  el('symbolSelect').value = currentSymbol;
  updateFavPinBtn();

  pendingWorkerMsg = null;
  worker.postMessage({ type: 'reset' });
  heatmap.resetData();
  osc.reset();

  ordersMap.clear();
  for (const o of st.orders || []) ordersMap.set(o.order_id, o);
  positionsMap.clear();
  for (const p of st.positions || []) positionsMap.set(p.symbol, p);
  recentEvents = st.recent_events || [];
  edgeEvents = recentEvents.filter((e) => isEdgeEvent(e)).slice(-100);
  zoneAlertHistory = Array.isArray(st.zone_alerts) ? st.zone_alerts.slice(-200) : [];
  unreadEdgeAlerts = 0;
  unreadZoneAlerts = 0;
  lastLoggedTapeRegime = 'NEUTRAL';
  lastLoggedTapeTs = 0;
  lastThinLogByZone.clear();
  zoneHudLatchedThin.clear();
  zoneHudLastRenderMs = 0;
  zoneHudLastHtml = '';
  heatmap.events = recentEvents;
  if (Array.isArray(st.zones)) {
    heatmap.zones = st.zones;
    dom.zones = st.zones;
    updateZonesBtnBadge(st.zones);
  }
  if (Array.isArray(st.zone_reactions)) {
    heatmap.zoneReactions = st.zone_reactions;
    renderZoneReactionHud(st.zone_reactions, true);
  }
  if (st.zone_settings) {
    zoneSettings = st.zone_settings;
    syncZoneSettingsUi();
  }
  if (st.health && st.health.ibkr_config && st.health.ibkr_config.equity_depth_rows && el('equityDepthSelect')) {
    el('equityDepthSelect').value = String(st.health.ibkr_config.equity_depth_rows);
  }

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
    pendingBackfillTrades = Array.isArray(bf.trades) ? bf.trades : [];
    workerInFlight += 1;
    worker.postMessage({
      type: 'batch',
      id: Date.now(),
      columns: bf.columns,
      minTick: viewport.minTick,
      contrast: contrastGain,
      scheme: lutScheme,
    });
  } else {
    pendingBackfillTrades = [];
    if (bf.trades && bf.trades.length) {
      heatmap.pushTrades(bf.trades, false);
    }
  }
  if (bf.trades && bf.trades.length) {
    tsPrints = bf.trades.slice(-120);
  } else {
    tsPrints = [];
  }
  renderTimeAndSales();
  syncOrdersToViews();
  syncPositionToViews();
  syncZoomDeltaBadge();
  updateHealthPills(st.health);
  renderSignalTape();
}

function connectWs() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const qs = new URLSearchParams({ tab_id: tabId });
  const initSym = pendingInitialSymbol || (connectWs._hasConnected ? currentSymbol : '');
  if (initSym) qs.set('symbol', initSym);
  pendingInitialSymbol = '';
  connectWs._hasConnected = true;
  ws = new WebSocket(`${proto}://${location.host}/ws/stream?${qs.toString()}`);
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'init_state') {
      hydrateState(msg.state);
    } else if (msg.type === 'health_update') {
      updateHealthPills(msg.health);
    } else if (msg.type === 'market_frame') {
      if (msg.symbol !== currentSymbol) return;
      if (viewport.autoCenter && msg.bbo_bid > 0 && msg.bbo_ask > 0) {
        viewport.anchorPrice = viewport.snapPrice(0.5 * (msg.bbo_bid + msg.bbo_ask));
      }
      el('bboPill').textContent = formatBboPill(msg.bbo_bid, msg.bbo_ask, msg.last_price);
      const liveMark = (msg.bbo_bid > 0 && msg.bbo_ask > 0) ? 0.5 * (msg.bbo_bid + msg.bbo_ask) : Number(msg.last_price || 0);
      if (liveMark > 0) refreshLivePositionPnl(liveMark);
      heatmap.levels = msg.structural_levels || {};
      if (Array.isArray(msg.zones)) {
        heatmap.zones = msg.zones;
        dom.zones = msg.zones;
        updateZonesBtnBadge(msg.zones);
      }
      if (Array.isArray(msg.zone_reactions)) {
        heatmap.zoneReactions = msg.zone_reactions;
        if (document.hidden) hiddenDomDirty = true;
        else renderZoneReactionHud(msg.zone_reactions);
      }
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
        dispatchWorkerColumn({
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
        if (document.hidden) hiddenDomDirty = true;
        else renderTimeAndSales();
      }
      markDirty();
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
        if (msg.event_type === 'ZONE_ENTRY' || msg.event_type === 'ZONE_REACTION') {
          zoneAlertHistory.push(msg);
          if (zoneAlertHistory.length > 200) zoneAlertHistory.shift();
          if (signalTab !== 'zones') unreadZoneAlerts += 1;
          const isThinBook = Boolean(msg.metrics && msg.metrics.book_thin);
          // Sound & toast ONLY for strong Zone Reactions (score >= 85) where defending book is not thin
          if (msg.event_type === 'ZONE_REACTION' && Number(msg.score || 0) >= 85 && !isThinBook) {
            playZoneChime(msg.event_type, msg.bias);
            showToast(`🎯 ${msg.summary}`, msg.bias === 'bull' ? 'ok' : (msg.bias === 'bear' ? 'warn' : ''));
          }
        } else if (msg.event_type === 'CLIMAX_REVERSAL') {
          playZoneChime('CLIMAX_REVERSAL', msg.bias);
          const dirTxt = msg.bias === 'bull' ? 'TURNING UP' : 'TURNING DOWN';
          showToast(`🔄 ${dirTxt}: ${msg.summary}`, msg.bias === 'bull' ? 'ok' : 'warn');
        } else if (msg.event_type === 'DELTA_EXTREME') {
          // Silent watch on futures only (no sound chime until reversal is confirmed); ignore on stocks
          if (currentSpec && currentSpec.is_future) {
            showToast(`👀 ${msg.summary}`, '');
          }
        }
        if (isEdgeEvent(msg)) {
          pushEdgeEvent(msg);
        }
        if (document.hidden) hiddenDomDirty = true;
        else renderSignalTape();
        markDirty();
      }
    } else if (msg.type === 'diagnostic' && (msg.level === 'error' || msg.level === 'warn')) {
      if (Number(msg.code) !== 2152) {
        showToast(`IBKR [${msg.code}]: ${msg.message}`, msg.level === 'error' ? 'err' : 'warn');
      }
    }
  };
  ws.onclose = () => setTimeout(connectWs, 1800);
}

// --- Load & Manage Watchlists (Synced with Live Charts 8799) ---
let namedWatchlists = {};
let favoritesName = 'Bookmap Favorites';
let selectedWlName = 'Bookmap Favorites';

function updateFavPinBtn() {
  const btn = el('favPinBtn');
  if (!btn) return;
  const favEntry = namedWatchlists[favoritesName];
  const isPinned = Boolean(favEntry && Array.isArray(favEntry.symbols) && favEntry.symbols.includes(currentSymbol));
  btn.textContent = isPinned ? '★' : '☆';
  btn.classList.toggle('btn-fav-on', isPinned);
  btn.title = isPinned
    ? `Unpin ${currentSymbol} from ${favoritesName}`
    : `Pin ${currentSymbol} to ${favoritesName}`;
}

function populateSymbolSelectWatchlists(data) {
  const sel = el('symbolSelect');
  if (!sel) return;
  sel.querySelectorAll('optgroup[data-dyn-wl="1"]').forEach((g) => g.remove());
  const epsGrp = el('epsWatchlistGroup');

  const appendGroup = (label, syms) => {
    if (!Array.isArray(syms) || !syms.length) return;
    const grp = document.createElement('optgroup');
    grp.label = label;
    grp.dataset.dynWl = '1';
    for (const s of syms) {
      const opt = document.createElement('option');
      opt.value = s;
      opt.textContent = s;
      grp.appendChild(opt);
    }
    if (epsGrp) sel.insertBefore(grp, epsGrp);
    else sel.appendChild(grp);
  };

  // 1. Bookmap Favorites first (if non-empty)
  const favMeta = namedWatchlists[favoritesName];
  if (favMeta && Array.isArray(favMeta.symbols) && favMeta.symbols.length) {
    appendGroup(`★ ${favoritesName}`, favMeta.symbols);
  }
  // 2. Other custom watchlists synced with 8799
  for (const [name, meta] of Object.entries(namedWatchlists)) {
    if (name === favoritesName || meta.source !== 'custom') continue;
    appendGroup(`★ ${name}`, meta.symbols || []);
  }
  // 3. EPs Watchlist group (preserve legacy structure)
  if (epsGrp && data && data.watchlists) {
    epsGrp.innerHTML = '';
    for (const item of data.watchlists.eps_watchlist || []) {
      const opt = document.createElement('option');
      opt.value = item.symbol;
      opt.textContent = item.symbol;
      epsGrp.appendChild(opt);
    }
  }
  // Preserve current symbol selection if present
  if ([...sel.options].some((o) => o.value === currentSymbol)) {
    sel.value = currentSymbol;
  }
}

function renderWatchlistDialog() {
  const sel = el('wlSelect');
  const srcPill = el('wlSourcePill');
  const delBtn = el('wlDeleteBtn');
  const editRow = el('wlEditRow');
  const chips = el('wlChips');
  const cntPill = el('wlCountPill');
  if (!sel || !chips) return;

  const names = Object.keys(namedWatchlists);
  // Put Favorites and custom lists first for quick access
  names.sort((a, b) => {
    if (a === favoritesName) return -1;
    if (b === favoritesName) return 1;
    const sa = namedWatchlists[a].source === 'custom' ? 0 : (namedWatchlists[a].source === 'preset' ? 1 : 2);
    const sb = namedWatchlists[b].source === 'custom' ? 0 : (namedWatchlists[b].source === 'preset' ? 1 : 2);
    if (sa !== sb) return sa - sb;
    return a.localeCompare(b);
  });

  if (!names.includes(selectedWlName)) {
    selectedWlName = names.includes(favoritesName) ? favoritesName : (names[0] || favoritesName);
  }

  sel.innerHTML = '';
  for (const name of names) {
    const meta = namedWatchlists[name];
    const opt = document.createElement('option');
    opt.value = name;
    const tag = meta.source === 'custom' ? '★' : (meta.source === 'preset' ? '•' : 'EP');
    opt.textContent = `${tag} ${name} (${(meta.symbols || []).length})`;
    sel.appendChild(opt);
  }
  if (names.length) sel.value = selectedWlName;

  const cur = namedWatchlists[selectedWlName];
  const syms = cur ? (cur.symbols || []) : [];
  const editable = Boolean(cur && cur.editable);
  if (cntPill) cntPill.textContent = `${syms.length} ticker${syms.length === 1 ? '' : 's'}`;
  if (srcPill) {
    srcPill.textContent = cur ? (cur.source === 'custom' ? 'Custom' : (cur.source === 'preset' ? 'Preset' : 'EPs')) : 'New';
  }
  if (delBtn) delBtn.disabled = !editable;
  if (editRow) editRow.style.display = editable ? 'flex' : 'none';

  chips.innerHTML = '';
  if (!syms.length) {
    const empty = document.createElement('span');
    empty.style.cssText = 'font-size:10.5px;color:var(--text-muted);padding:6px;';
    empty.textContent = editable ? 'No tickers yet — add symbols above or click ★ in the top bar.' : 'No tickers in this list.';
    chips.appendChild(empty);
    return;
  }
  for (const s of syms) {
    const chip = document.createElement('span');
    chip.className = 'wl-chip';
    const sb = document.createElement('button');
    sb.type = 'button';
    sb.className = 'wl-chip-sym';
    sb.textContent = s;
    sb.title = `Load ${s} on Bookmap`;
    sb.addEventListener('click', () => {
      el('watchlistDialog').close();
      selectSymbol(s);
    });
    chip.appendChild(sb);
    if (editable) {
      const rb = document.createElement('button');
      rb.type = 'button';
      rb.className = 'wl-chip-del';
      rb.textContent = '×';
      rb.title = `Remove ${s} from ${selectedWlName}`;
      rb.addEventListener('click', async () => {
        const res = await apiPost('/api/watchlists/symbol/remove', { name: selectedWlName, symbol: s });
        if (res && res.named_watchlists) {
          applyWatchlistsPayload({ named_watchlists: res.named_watchlists, favorites_name: res.favorites_name });
        }
      });
      chip.appendChild(rb);
    }
    chips.appendChild(chip);
  }
}

function applyWatchlistsPayload(data) {
  if (!data) return;
  if (data.favorites_name) favoritesName = data.favorites_name;
  if (data.named_watchlists) namedWatchlists = data.named_watchlists;
  populateSymbolSelectWatchlists(data);
  updateFavPinBtn();
  const dlg = el('watchlistDialog');
  if (dlg && dlg.open) renderWatchlistDialog();
}

async function loadWatchlists() {
  try {
    const resp = await fetch('/api/watchlists');
    const data = await resp.json();
    applyWatchlistsPayload(data);
  } catch { /* ignore offline */ }
}

// --- Wire UI Controls ---
async function selectSymbol(sym) {
  const res = await apiPost('/api/symbol/select', {
    symbol: sym,
    group_ticks: Number(el('groupTicksSelect').value) || undefined,
    tab_id: tabId,
  });
  if (res) {
    hydrateState(res);
    try {
      window.history.replaceState(null, '', `/?symbol=${encodeURIComponent(currentSymbol)}`);
    } catch { /* ignore history API restrictions */ }
  }
}

const newTabBtn = el('newTabBtn');
if (newTabBtn) {
  newTabBtn.addEventListener('click', () => {
    window.open('/?new_tab=1', '_blank', 'noopener');
  });
}

el('symbolSelect').addEventListener('change', (e) => selectSymbol(e.target.value));
el('execSymbolSelect').addEventListener('change', async (e) => {
  const res = await apiPost('/api/symbol/exec-target', {
    exec_symbol: e.target.value,
    symbol: currentSymbol,
    tab_id: tabId,
  });
  if (res) {
    execSymbol = res.exec_symbol || e.target.value;
    execSpec = res.exec_instrument || execSpec;
    heatmap.execMultiplier = Number(execSpec.multiplier || 1.0);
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
el('lutSelect').addEventListener('change', (e) => { lutScheme = e.target.value; markDirty(true); });
el('contrastSlider').addEventListener('input', (e) => { contrastGain = Number(e.target.value) || 1.1; markDirty(true); });
el('signalModeSelect').addEventListener('change', (e) => { heatmap.signalMode = e.target.value; markDirty(true); });
el('minDotInput').addEventListener('change', (e) => { heatmap.minBubbleSize = Math.max(1, Number(e.target.value) || 1); markDirty(true); });
el('showLevelsChk').addEventListener('change', (e) => { heatmap.showLevels = e.target.checked; markDirty(true); });
el('autoCenterBtn').addEventListener('click', () => {
  viewport.autoCenter = !viewport.autoCenter;
  el('autoCenterBtn').classList.toggle('btn-active', viewport.autoCenter);
  markDirty(true);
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
  const res = await apiPost('/api/replay/control', {
    action: recording ? 'record_stop' : 'record_start',
    symbol: currentSymbol,
    tab_id: tabId,
  });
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
  const stopPts = Number(el('stopPtsInput').value);
  if (Number.isFinite(stopPts) && stopPts > 0) body.default_stop_pts = stopPts;
  return apiPost('/api/risk/config', body);
};
[
  'sizingModeSelect', 'riskDollarsInput', 'fixedQtyInput', 'stopPtsInput',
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
const execAction = async (action, extra = {}) => {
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
  const prevSlSnaps = action === 'breakeven'
    ? [...ordersMap.values()]
        .filter((o) => o.symbol === execSymbol && ACTIVE_ORDER_STATUSES.includes(o.status) && String(o.role || '').startsWith('SL'))
        .map(snapshotOrderForUndo)
    : [];
  const res = await apiPost('/api/order/action', {
    symbol: execSymbol,
    action,
    qty: (isEntry && autoBracket && sizingMode === 'risk') ? null : fixedQty,
    attach_bracket: isEntry && autoBracket,
    stop_pts: (isEntry && autoBracket) ? getStopPtsDist() : undefined,
    ...extra,
  });
  if (res) {
    if (res.order) {
      ordersMap.set(res.order.order_id, res.order);
      syncOrdersToViews();
    } else if (res.orders) {
      for (const o of res.orders) ordersMap.set(o.order_id, o);
      syncOrdersToViews();
    }
    if (action === 'breakeven' && prevSlSnaps.length && Number(res.moved || 0) > 0) {
      const roles = prevSlSnaps.map((s) => s.role).join('+');
      pushOrderUndo(execSymbol, `${roles} before BE`, prevSlSnaps);
      showToast(`BREAKEVEN moved ${roles}`, 'ok', { label: 'Undo', onClick: undoLastOrderMove });
    } else if (action.startsWith('scale_') && res.qty != null) {
      showToast(`Closed ${res.pct}% (${res.qty} ${execSymbol}, ${res.remaining_qty} left)`, 'ok');
    } else {
      showToast(`${action.toUpperCase()} executed`, 'ok');
    }
    if (action === 'flatten') cancelPreview();
  }
};
el('joinBidBtn').addEventListener('click', () => execAction('join_bid'));
el('joinAskBtn').addEventListener('click', () => execAction('join_ask'));
el('liftAskBtn').addEventListener('click', () => execAction('lift_ask'));
el('hitBidBtn').addEventListener('click', () => execAction('hit_bid'));
el('breakevenBtn').addEventListener('click', () => execAction('breakeven'));
if (el('undoOrderBtn')) el('undoOrderBtn').addEventListener('click', undoLastOrderMove);
if (el('scale25Btn')) el('scale25Btn').addEventListener('click', () => execAction('scale_25'));
el('scale50Btn').addEventListener('click', () => execAction('scale_50'));
if (el('scale75Btn')) el('scale75Btn').addEventListener('click', () => execAction('scale_75'));
if (el('scaleCustomBtn')) {
  el('scaleCustomBtn').addEventListener('click', () => {
    const pct = Number(el('customScalePctInput') && el('customScalePctInput').value);
    if (!Number.isFinite(pct) || pct <= 0 || pct > 100) {
      showToast('Enter a close percent between 1 and 100.', 'err');
      return;
    }
    execAction('scale_pct', { pct });
  });
}
el('reverseBtn').addEventListener('click', () => execAction('reverse'));
el('cancelAllBtn').addEventListener('click', () => execAction('cancel_all'));
el('flattenBtn').addEventListener('click', () => execAction('flatten'));

el('stageStop').addEventListener('input', () => {
  el('stageSubmitBtn').disabled = !(Number(el('stageStop').value) > 0);
});
const applyPreviewOrderType = (nextType) => {
  if (!previewBracket) return;
  previewBracket.order_type = nextType;
  if (nextType === 'MKT') {
    if (previewBracket.entry_price != null) previewBracket.ref_price = previewBracket.entry_price;
    previewBracket.entry_price = null;
  } else if (previewBracket.entry_price == null) {
    previewBracket.entry_price = previewBracket.ref_price || viewport.anchorPrice;
  }
  recalcPreview(previewBracket, '');
};
if (el('prevOrderTypeSelect')) {
  el('prevOrderTypeSelect').addEventListener('change', (e) => applyPreviewOrderType(e.target.value));
}
if (el('stageEntryType')) {
  el('stageEntryType').addEventListener('change', (e) => applyPreviewOrderType(e.target.value));
}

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
    legendDialog.scrollTop = 0;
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
    equity_depth_rows: el('equityDepthSelect') ? Number(el('equityDepthSelect').value) : 20,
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

// --- X / Y Zoom & Horizontal Pan Controls ---
function syncZoomDeltaBadge() {
  const b = el('zoomDeltaBadge');
  if (!b) return;
  if (viewport.domRowStride > 1) {
    b.textContent = `Row Δ ${viewport.domStepPrice.toFixed(viewport.decimals)}`;
    b.classList.remove('hidden');
  } else {
    b.classList.add('hidden');
  }
}
viewport.onZoomChange = () => { syncZoomDeltaBadge(); markDirty(true); };
if (el('zoomXInBtn')) el('zoomXInBtn').addEventListener('click', () => heatmap.zoomX(1.25));
if (el('zoomXOutBtn')) el('zoomXOutBtn').addEventListener('click', () => heatmap.zoomX(0.8));
if (el('zoomYInBtn')) el('zoomYInBtn').addEventListener('click', () => heatmap.zoomY(1.38));
if (el('zoomYOutBtn')) el('zoomYOutBtn').addEventListener('click', () => heatmap.zoomY(0.72));
if (el('zoomResetBtn')) el('zoomResetBtn').addEventListener('click', () => { heatmap.resetView(); syncZoomDeltaBadge(); });
if (el('jumpLiveBtn')) el('jumpLiveBtn').addEventListener('click', () => heatmap.jumpToLive());

// --- Per-Ticker Price Zones & Reaction Monitor ---
let zoneSettings = { show_daily_mas: true, show_hourly_mas: true, show_4h_mas: true, show_intraday_mas: true, show_drendel_gaps: true, show_trendlab_pivots: true, zone_tol_ticks: 4 };
let activeZonesList = [];

function syncZoneSettingsUi() {
  if (el('zDailyMaChk')) el('zDailyMaChk').checked = Boolean(zoneSettings.show_daily_mas);
  if (el('zHourlyMaChk')) el('zHourlyMaChk').checked = Boolean(zoneSettings.show_hourly_mas);
  if (el('z4hMaChk')) el('z4hMaChk').checked = Boolean(zoneSettings.show_4h_mas ?? true);
  if (el('zIntradayMaChk')) el('zIntradayMaChk').checked = Boolean(zoneSettings.show_intraday_mas ?? true);
  if (el('zDrendelChk')) el('zDrendelChk').checked = Boolean(zoneSettings.show_drendel_gaps);
  if (el('zTrendlabPivotsChk')) el('zTrendlabPivotsChk').checked = Boolean(zoneSettings.show_trendlab_pivots ?? true);
  if (el('zTolTicksInput')) el('zTolTicksInput').value = String(zoneSettings.zone_tol_ticks || 4);
}

function renderZoneReactionHud(reactions, force = false) {
  const hud = el('zoneReactionHud');
  if (!hud) return;
  const nowMs = Date.now();
  const incoming = Array.isArray(reactions) ? reactions : [];
  let newThinAppeared = false;
  let edgeUpdated = false;

  // Latch any thin-book warnings for 6s so they stay readable & log into Key Edge once/60s/zone
  for (const r of incoming) {
    if (r.book_thin) {
      const zid = r.id || r.label;
      if (!zoneHudLatchedThin.has(zid)) newThinAppeared = true;
      zoneHudLatchedThin.set(zid, { row: { ...r }, expiresAt: nowMs + 6000 });
      const prevLog = lastThinLogByZone.get(zid) || 0;
      if (nowMs - prevLog > 60000) {
        lastThinLogByZone.set(zid, nowMs);
        pushEdgeEvent({
          id: `thin_${zid}_${nowMs}`,
          ts_ns: nowMs * 1e6,
          symbol: currentSymbol,
          event_type: 'BOOK_THIN_ZONE',
          price: Number(0.5 * (Number(r.low || 0) + Number(r.high || 0)) || viewport.anchorPrice || 0),
          score: 88,
          bias: 'neutral',
          level_context: r.label,
          synthetic: true,
          summary: `Defending orders at ${r.label} thinned out — skip fading this level`,
        });
        edgeUpdated = true;
      }
    }
  }
  if (edgeUpdated && !document.hidden) renderSignalTape();

  // Prune expired thin-book latches
  for (const [zid, entry] of [...zoneHudLatchedThin.entries()]) {
    if (entry.expiresAt <= nowMs) zoneHudLatchedThin.delete(zid);
  }

  // Throttle routine HUD updates to every 1.5s so text stays calm and readable
  if (!force && !newThinAppeared && (nowMs - zoneHudLastRenderMs) < 1500) {
    return;
  }
  zoneHudLastRenderMs = nowMs;

  // Merge active latched thin-book rows + live INSIDE / NEAR rows (no duplicates)
  const byId = new Map();
  for (const [zid, entry] of zoneHudLatchedThin.entries()) {
    byId.set(zid, { ...entry.row, _isThin: true });
  }
  for (const r of incoming) {
    const zid = r.id || r.label;
    if (!byId.has(zid)) {
      byId.set(zid, { ...r, _isThin: Boolean(r.book_thin) });
    }
  }

  const merged = [...byId.values()];
  merged.sort((a, b) => {
    const pa = a._isThin ? 0 : (a.status === 'INSIDE' ? 1 : 2);
    const pb = b._isThin ? 0 : (b.status === 'INSIDE' ? 1 : 2);
    if (pa !== pb) return pa - pb;
    return String(a.label || '').localeCompare(String(b.label || ''));
  });
  const list = merged.slice(0, 2);

  if (!list.length) {
    if (zoneHudLastHtml !== '') {
      hud.classList.add('hidden');
      hud.innerHTML = '';
      zoneHudLastHtml = '';
    }
    return;
  }

  const html = list.map((r) => {
    let vCls = 'neutral';
    let vTxt = 'WATCHING';
    let hint = 'Approaching level';
    if (r._isThin || r.verdict === "BOOK THIN · DON'T FADE") {
      vCls = 'thin';
      vTxt = "⚠ BOOK THIN · DON'T FADE";
      hint = 'Skip fade — level likely breaks';
    } else if (r.verdict === 'BREAKING UP') {
      vCls = 'bull';
      vTxt = 'BREAKING UP';
      hint = 'Momentum pushing through';
    } else if (r.verdict === 'BREAKING DOWN') {
      vCls = 'bear';
      vTxt = 'BREAKING DOWN';
      hint = 'Momentum pushing through';
    } else if (r.verdict === 'DEFENDED (BULL)') {
      vCls = 'bull';
      vTxt = 'DEFENDED';
      hint = 'Orders holding level';
    } else if (r.verdict === 'REJECTED (BEAR)') {
      vCls = 'bear';
      vTxt = 'REJECTED';
      hint = 'Orders holding level';
    } else if (r.status === 'INSIDE') {
      vCls = 'neutral';
      vTxt = 'INSIDE ZONE';
      hint = 'Watching reaction';
    } else {
      vCls = 'neutral';
      vTxt = 'NEAR ZONE';
      hint = 'Approaching level';
    }
    const rawTip = `Δ${r.delta >= 0 ? '+' : ''}${Math.round(r.delta || 0)} · Book ${r.book_defense >= 0 ? '+' : ''}${Math.round(r.book_defense || 0)}`;
    return `
      <div class="zone-hud-row" title="${r.label}: ${hint} (${rawTip})">
        <span class="zone-swatch" style="background:${r.color || '#38bdf8'}"></span>
        <strong>${r.label}</strong>
        <span class="zone-verdict ${vCls}">${vTxt}</span>
        <span class="zone-hud-hint">${hint}</span>
      </div>
    `;
  }).join('');

  if (html !== zoneHudLastHtml) {
    hud.classList.remove('hidden');
    hud.innerHTML = html;
    zoneHudLastHtml = html;
  }
}

function updateZonesBtnBadge(zones) {
  const btn = el('zonesModalBtn');
  if (!btn) return;
  const cnt = Array.isArray(zones) ? zones.filter((z) => z.enabled !== false).length : 0;
  btn.textContent = cnt > 0 ? `🎯 Zones (${cnt})` : '🎯 Zones';
}

function renderZonesDialog(zones, reactions = []) {
  updateZonesBtnBadge(zones);
  if (!el('zonesList')) return;
  if (el('zonesSymTitle')) el('zonesSymTitle').textContent = currentSymbol;
  if (el('zonesCountPill')) el('zonesCountPill').textContent = `${zones.length} zones`;
  const reactById = new Map((reactions || []).map((r) => [r.id, r]));
  const box = el('zonesList');
  if (!zones.length) {
    box.innerHTML = `<span style="font-size:10px;color:var(--text-muted);padding:4px;">No active zones for ${currentSymbol}. Add a custom price/range above or toggle Daily/1H MAs.</span>`;
    return;
  }
  const d = viewport.decimals;
  const visTop = viewport.yToPrice(0);
  const visBot = viewport.yToPrice(viewport.height || 500);
  const refPx = viewport.anchorPrice || 0;
  box.innerHTML = zones.map((z) => {
    const r = reactById.get(z.id);
    const isThinVerdict = Boolean(r && r.verdict === "BOOK THIN · DON'T FADE");
    const thinTip = 'Orders defending this level are thinner than the attacking side — do not fade here';
    const rBadge = r
      ? `<span class="zone-verdict ${isThinVerdict ? 'thin' : (r.bias === 'bull' ? 'bull' : (r.bias === 'bear' ? 'bear' : 'neutral'))}"${isThinVerdict ? ` title="${thinTip}"` : ''}>${r.status}: ${isThinVerdict ? `⚠ ${r.verdict}` : r.verdict}</span>`
        + ((!isThinVerdict && r.book_thin) ? `<span class="zone-verdict thin" title="${thinTip}">⚠ BOOK THIN · DON'T FADE</span>` : '')
      : '';
    const isCustom = z.kind === 'custom';
    const lo = Number(z.low);
    const hi = Number(z.high);
    const mid = 0.5 * (lo + hi);
    const onScreen = hi >= visBot && lo <= visTop;
    const dist = mid - refPx;
    const posBadge = onScreen
      ? '<span class="zone-verdict bull" title="Visible inside current chart viewport">ON SCREEN</span>'
      : `<span class="pill" style="font-size:8.5px;padding:0 4px;color:var(--text-muted);" title="Outside current viewport — click Go to jump">${dist >= 0 ? '↑ +' : '↓ −'}${Math.abs(dist).toFixed(d)}</span>`;
    const rangeTxt = Math.abs(hi - lo) < viewport.minTick * 0.5
      ? lo.toFixed(d)
      : `${lo.toFixed(d)}–${hi.toFixed(d)}`;
    return `
      <div class="zone-item">
        <span style="display:flex;align-items:center;gap:5px;min-width:0;flex:1;flex-wrap:wrap;">
          ${isCustom ? `<input type="checkbox" data-z-en="${z.id}" ${z.enabled ? 'checked' : ''} title="Enable zone" />` : ''}
          <span class="zone-swatch" style="background:${z.color || '#38bdf8'}"></span>
          <strong>${z.label}</strong>
          <span style="color:var(--text-muted)">${rangeTxt}</span>
          ${posBadge}
          ${rBadge}
        </span>
        <span style="display:inline-flex;gap:3px;flex-shrink:0;">
          <button type="button" data-z-go="${mid}" style="padding:0 5px;font-size:9.5px;" title="Pan chart to this zone">Go</button>
          ${isCustom ? `<button type="button" data-z-rm="${z.id}" style="padding:0 5px;font-size:10px;">×</button>` : ''}
        </span>
      </div>
    `;
  }).join('');
  box.querySelectorAll('button[data-z-go]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const targetPx = Number(btn.dataset.zGo);
      if (targetPx > 0) {
        viewport.autoCenter = false;
        el('autoCenterBtn').classList.remove('btn-active');
        viewport.anchorPrice = viewport.snapPrice(targetPx);
        el('zonesDialog').close();
        showToast(`Panned to ${viewport.anchorPrice.toFixed(viewport.decimals)} (click Ctr to re-center on BBO)`, 'ok');
      }
    });
  });
  box.querySelectorAll('input[data-z-en]').forEach((chk) => {
    chk.addEventListener('change', async () => {
      const res = await apiPost('/api/zones/update', { symbol: currentSymbol, id: chk.dataset.zEn, enabled: chk.checked });
      if (res && res.zones) {
        activeZonesList = res.zones;
        heatmap.zones = res.zones;
        dom.zones = res.zones;
        renderZonesDialog(res.zones, heatmap.zoneReactions);
      }
    });
  });
  box.querySelectorAll('button[data-z-rm]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const res = await apiPost('/api/zones/remove', { symbol: currentSymbol, id: btn.dataset.zRm });
      if (res && res.zones) {
        activeZonesList = res.zones;
        heatmap.zones = res.zones;
        dom.zones = res.zones;
        renderZonesDialog(res.zones, heatmap.zoneReactions);
      }
    });
  });
}

async function openZonesDialog() {
  try {
    const resp = await fetch(`/api/zones?symbol=${encodeURIComponent(currentSymbol)}`);
    const data = await resp.json();
    if (data && data.ok) {
      zoneSettings = data.settings || zoneSettings;
      activeZonesList = data.zones || [];
      heatmap.zones = activeZonesList;
      dom.zones = activeZonesList;
      syncZoneSettingsUi();
      renderZonesDialog(activeZonesList, data.reactions || []);
    }
  } catch { /* ignore */ }
  if (el('zonesDialog')) el('zonesDialog').showModal();
}

if (el('zonesModalBtn')) el('zonesModalBtn').addEventListener('click', openZonesDialog);
['zDailyMaChk', 'zHourlyMaChk', 'z4hMaChk', 'zIntradayMaChk', 'zDrendelChk', 'zTrendlabPivotsChk', 'zTolTicksInput'].forEach((id) => {
  const node = el(id);
  if (!node) return;
  node.addEventListener('change', async () => {
    const res = await apiPost('/api/zones/settings', {
      symbol: currentSymbol,
      show_daily_mas: el('zDailyMaChk').checked,
      show_hourly_mas: el('zHourlyMaChk').checked,
      show_4h_mas: el('z4hMaChk') ? el('z4hMaChk').checked : true,
      show_intraday_mas: el('zIntradayMaChk') ? el('zIntradayMaChk').checked : true,
      show_drendel_gaps: el('zDrendelChk').checked,
      show_trendlab_pivots: el('zTrendlabPivotsChk') ? el('zTrendlabPivotsChk').checked : true,
      zone_tol_ticks: Math.max(1, Math.min(40, Number(el('zTolTicksInput').value) || 4)),
    });
    if (res && res.zones) {
      zoneSettings = res.settings || zoneSettings;
      activeZonesList = res.zones;
      heatmap.zones = res.zones;
      dom.zones = res.zones;
      renderZonesDialog(res.zones, heatmap.zoneReactions);
    }
  });
});
if (el('zAddBtn')) {
  el('zAddBtn').addEventListener('click', async () => {
    const low = Number(el('zLowInput').value);
    const highRaw = el('zHighInput').value;
    const high = highRaw ? Number(highRaw) : null;
    if (!low || low <= 0) return showToast('Enter a valid price / low for the zone.', 'err');
    const res = await apiPost('/api/zones/add', {
      symbol: currentSymbol,
      label: el('zLabelInput').value.trim() || `Zone ${low.toFixed(viewport.decimals)}`,
      low,
      high,
      color: el('zColorInput').value || '#38bdf8',
      alert: true,
    });
    if (res && res.zones) {
      activeZonesList = res.zones;
      heatmap.zones = res.zones;
      dom.zones = res.zones;
      el('zLabelInput').value = '';
      el('zLowInput').value = '';
      el('zHighInput').value = '';
      renderZonesDialog(res.zones, heatmap.zoneReactions);
      showToast(`Added zone '${res.zone.label}' on ${currentSymbol}`, 'ok');
    }
  });
}
if (el('zPickChartBtn')) {
  el('zPickChartBtn').addEventListener('click', () => {
    el('zonesDialog').close();
    heatmap.pickingZone = true;
    showToast('Click any price on the Heatmap to pick zone level', 'warn');
  });
}
['sizingModeSelect', 'riskDollarsInput', 'fixedQtyInput', 'stopPtsInput', 'autoBracketChk', 'splitBracketChk', 'autoBeChk']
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
el('stopPtsInput').addEventListener('input', () => {
  const pts = Number(el('stopPtsInput').value);
  if (previewBracket && previewBracket.attach_bracket && pts > 0) {
    const execMt = execSpec.min_tick || currentSpec.min_tick || 0.25;
    const stopDist = Math.max(execMt, pts);
    const refEntry = previewBracket.entry_price != null
      ? previewBracket.entry_price
      : (previewBracket.ref_price || viewport.anchorPrice);
    previewBracket.stop_price = previewBracket.action === 'BUY'
      ? refEntry - stopDist
      : refEntry + stopDist;
    recalcPreview(previewBracket, 'stop_price');
  }
});

if (el('favPinBtn')) {
  el('favPinBtn').addEventListener('click', async () => {
    const res = await apiPost('/api/watchlists/favorite/toggle', { symbol: currentSymbol });
    if (res && res.named_watchlists) {
      applyWatchlistsPayload({ named_watchlists: res.named_watchlists, favorites_name: res.favorites_name });
      showToast(
        res.pinned ? `Pinned ${res.symbol} to ${favoritesName}` : `Removed ${res.symbol} from ${favoritesName}`,
        'ok',
      );
    }
  });
}
if (el('watchlistModalBtn')) {
  el('watchlistModalBtn').addEventListener('click', async () => {
    await loadWatchlists();
    renderWatchlistDialog();
    el('watchlistDialog').showModal();
  });
}
if (el('wlSelect')) {
  el('wlSelect').addEventListener('change', (e) => {
    selectedWlName = e.target.value;
    renderWatchlistDialog();
  });
}
async function handleWlCreate() {
  const inp = el('wlNewNameInput');
  const name = (inp && inp.value || '').trim();
  if (!name) return;
  const res = await apiPost('/api/watchlists/create', { name });
  if (res && res.named_watchlists) {
    selectedWlName = res.name || name;
    inp.value = '';
    applyWatchlistsPayload({ named_watchlists: res.named_watchlists, favorites_name: res.favorites_name });
    showToast(`Created watchlist '${selectedWlName}'`, 'ok');
  }
}
if (el('wlCreateBtn')) el('wlCreateBtn').addEventListener('click', handleWlCreate);
if (el('wlNewNameInput')) {
  el('wlNewNameInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); handleWlCreate(); }
  });
}
if (el('wlDeleteBtn')) {
  el('wlDeleteBtn').addEventListener('click', async () => {
    const target = selectedWlName;
    const res = await apiPost('/api/watchlists/delete', { name: target });
    if (res && res.named_watchlists) {
      selectedWlName = favoritesName;
      applyWatchlistsPayload({ named_watchlists: res.named_watchlists, favorites_name: res.favorites_name });
      showToast(`Deleted watchlist '${target}'`, 'ok');
    }
  });
}
async function handleWlAddSyms() {
  const inp = el('wlAddSymInput');
  const raw = (inp && inp.value || '').trim();
  if (!raw) return;
  const res = await apiPost('/api/watchlists/symbol/add', { name: selectedWlName, symbol: raw });
  if (res && res.named_watchlists) {
    inp.value = '';
    applyWatchlistsPayload({ named_watchlists: res.named_watchlists, favorites_name: res.favorites_name });
    showToast(`Updated '${selectedWlName}'`, 'ok');
  }
}
if (el('wlAddSymBtn')) el('wlAddSymBtn').addEventListener('click', handleWlAddSyms);
if (el('wlAddSymInput')) {
  el('wlAddSymInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); handleWlAddSyms(); }
  });
}
if (el('wlAddCurrentBtn')) {
  el('wlAddCurrentBtn').addEventListener('click', async () => {
    const res = await apiPost('/api/watchlists/symbol/add', { name: selectedWlName, symbol: currentSymbol });
    if (res && res.named_watchlists) {
      applyWatchlistsPayload({ named_watchlists: res.named_watchlists, favorites_name: res.favorites_name });
      showToast(`Added ${currentSymbol} to '${selectedWlName}'`, 'ok');
    }
  });
}

// Keyboard Hotkeys (disabled while typing inside inputs/dialogs)
window.addEventListener('keydown', (e) => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
  if (connDialog.open || armDialog.open || (legendDialog && legendDialog.open) || (el('watchlistDialog') && el('watchlistDialog').open)) return;
  if ((e.metaKey || e.ctrlKey) && !e.shiftKey && e.key.toLowerCase() === 'z') { e.preventDefault(); undoLastOrderMove(); return; }
  if (e.key === 'Enter' && previewBracket) { e.preventDefault(); commitPreview(); }
  else if (e.key === 'Escape' && previewBracket) cancelPreview();
  else if (e.key === 'b' || e.key === 'B') execAction('join_bid');
  else if (e.key === 's' || e.key === 'S') execAction('join_ask');
  else if (e.key === 'e' || e.key === 'E') execAction('breakeven');
  else if (e.key === 'h' || e.key === 'H') execAction('scale_50');
  else if (e.key === 'Escape') execAction('cancel_all');
  else if (e.shiftKey && (e.key === 'F' || e.key === 'f')) execAction('flatten');
});

// Resize handling + Visibility-aware dirty render scheduling
const onResize = () => {
  heatmap.resize();
  dom.resize();
  osc.resize();
  markDirty(true);
};
window.addEventListener('resize', onResize);

document.addEventListener('visibilitychange', () => {
  if (!document.hidden) {
    if (pendingWorkerMsg && workerInFlight < 2) {
      const next = pendingWorkerMsg;
      pendingWorkerMsg = null;
      dispatchWorkerColumn(next);
    }
    if (hiddenDomDirty) {
      hiddenDomDirty = false;
      renderTimeAndSales();
      renderZoneReactionHud(heatmap.zoneReactions);
      renderSignalTape();
    }
    markDirty(true);
  }
});

// Boot
syncSoundBtn();
if (el('soundToggleBtn')) {
  el('soundToggleBtn').addEventListener('click', () => {
    soundEnabled = !soundEnabled;
    try { localStorage.setItem('bm_sound_enabled', soundEnabled ? '1' : '0'); } catch { /* ignore */ }
    syncSoundBtn();
    if (soundEnabled) playZoneChime('CLIMAX_REVERSAL', 'bull');
    showToast(soundEnabled ? 'Important alert chimes enabled (Confirmed Reversals & Strong Zone Reactions)' : 'Important alert chimes muted', 'ok');
  });
}
if (el('sigTabEdge')) {
  el('sigTabEdge').addEventListener('click', () => {
    signalTab = 'edge';
    unreadEdgeAlerts = 0;
    renderSignalTape();
  });
}
if (el('sigTabAll')) {
  el('sigTabAll').addEventListener('click', () => {
    signalTab = 'all';
    renderSignalTape();
  });
}
if (el('sigTabZones')) {
  el('sigTabZones').addEventListener('click', () => {
    signalTab = 'zones';
    unreadZoneAlerts = 0;
    renderSignalTape();
  });
}
if (el('signalModeSelect')) {
  heatmap.signalMode = el('signalModeSelect').value || 'edge';
}
if (el('clearZoneAlertsBtn')) {
  el('clearZoneAlertsBtn').addEventListener('click', async () => {
    const res = await apiPost('/api/zones/alerts/clear', { symbol: currentSymbol });
    if (res && res.ok) {
      zoneAlertHistory = [];
      unreadZoneAlerts = 0;
      renderSignalTape();
      showToast(`Cleared zone alert history for ${currentSymbol}`, 'ok');
    }
  });
}
clearStagedBracket();
loadWatchlists();
connectWs();
markDirty(true);
