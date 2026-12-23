import { LiveChartEngine } from './chart_engine.js?v=9';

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
  adaptive_mode: 'Off',
  allow_outside_rth: true,
  equity_overnight_routing: false,
  account_equity_usd: 100000,
  max_pos_pct: 25,
  max_pos_cap_enabled: true,
};
let sessionStopouts = 0;
let quotesMap = new Map();
let ordersMap = new Map();
let positionsMap = new Map();
let lastWlRenderKey = '';
let pendingSwitchSym = '';
let sortCol = 'symbol';
let sortAsc = true;
let liveArmed = false;
let preview = null;
let lastAssetIsFuture = null;
let currentTfAtr14 = null;
let currentMorales = null;
let currentPinePayload = {};
let userPickedEquityStopMode = false;
let showMoralesOverlay = (() => {
  try { return localStorage.getItem('lc_show_morales') !== '0'; } catch { return true; }
})();
const stopDefaultsByMode = { uc_low: 0.2, atr: 1.0, pct: 1.5, usd: 1.0 };
const lastPosStateBySym = new Map();
function todayEtStr() {
  try {
    return new Intl.DateTimeFormat('en-CA', { timeZone: 'America/New_York' }).format(new Date());
  } catch {
    return new Date().toISOString().slice(0, 10);
  }
}
function loadReentryMap() {
  try { return JSON.parse(localStorage.getItem('lc_morales_reentry') || '{}') || {}; } catch { return {}; }
}
function saveReentryMap(m) {
  try { localStorage.setItem('lc_morales_reentry', JSON.stringify(m)); } catch { /* ignore */ }
}
function getReentryState(sym) {
  const m = loadReentryMap();
  const key = `${sym}:${todayEtStr()}`;
  return m[key] || null;
}
function setReentryState(sym, state) {
  const m = loadReentryMap();
  const key = `${sym}:${todayEtStr()}`;
  if (state && state.armed) m[key] = state;
  else delete m[key];
  saveReentryMap(m);
  syncReentryBanner();
}
function syncReentryBanner() {
  const st = getReentryState(activeSymbol);
  const macdBull = Boolean(currentPinePayload && currentPinePayload.morales_620 && currentPinePayload.morales_620.latest && currentPinePayload.morales_620.latest.macd_bull);
  if (chart && typeof chart.setReentryBanner === 'function') {
    chart.setReentryBanner(st ? { ...st, triggered: macdBull } : null);
  }
}
let loadSeq = 0;
let alertRules = [];
let alertEvents = [];
let unreadAlerts = 0;
let pulseTimer = null;
let autoTrails = {};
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

let _audioCtx = null;
function _unlockAudioCtx() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    if (!_audioCtx) _audioCtx = new AudioCtx();
    if (_audioCtx.state === 'suspended') _audioCtx.resume().catch(() => {});
    return _audioCtx;
  } catch {
    return null;
  }
}
['pointerdown', 'keydown'].forEach((ev) => {
  window.addEventListener(ev, _unlockAudioCtx, { once: true, passive: true });
});

async function playAlertChime() {
  if (!el('alertSoundChk') || !el('alertSoundChk').checked) return;
  try {
    const ctx = _unlockAudioCtx();
    if (!ctx) return;
    if (ctx.state === 'suspended') await ctx.resume();
    const t0 = ctx.currentTime;
    const playTone = (freq, start, dur) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, start);
      gain.gain.setValueAtTime(0.001, start);
      gain.gain.linearRampToValueAtTime(0.11, start + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.001, start + dur);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(start);
      osc.stop(start + dur + 0.02);
    };
    playTone(880, t0, 0.14);
    playTone(1175, t0 + 0.13, 0.22);
  } catch { /* ignore autoplay restrictions */ }
}

function currentEtSessionTag() {
  try {
    const parts = new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/New_York', weekday: 'short', hour: '2-digit', minute: '2-digit', hour12: false,
    }).formatToParts(new Date());
    const get = (k) => (parts.find((p) => p.type === k) || {}).value || '';
    const wd = get('weekday');
    const hhmm = Number(get('hour')) * 100 + Number(get('minute'));
    const isWknd = wd === 'Sat' || (wd === 'Fri' && hhmm >= 2000) || (wd === 'Sun' && hhmm < 2000);
    if (isWknd) return 'OVN';
    if (hhmm >= 2000 || hhmm < 350) return 'OVN';
    if (hhmm < 930) return 'PRE';
    if (hhmm < 1600) return 'LIVE';
    return 'AH';
  } catch {
    return 'LIVE';
  }
}

function syncExtPriceLine(sym) {
  if (!chart || (activeTf !== '1D' && activeTf !== '1W')) {
    if (chart) chart.updateExtPriceLine(0, 0, '');
    return;
  }
  const q = quotesMap.get(sym) || {};
  const px = Number(q.last || 0) || ((Number(q.bid || 0) > 0 && Number(q.ask || 0) > 0) ? 0.5 * (Number(q.bid) + Number(q.ask)) : 0);
  const pc = Number(q.close || 0);
  chart.updateExtPriceLine(px, pc, currentEtSessionTag());
}

let indConfig = {
  ma_configs: [
    { id: 'ema_10', type: 'ema', period: 10, color: '#38bdf8', enabled: true },
    { id: 'ema_20', type: 'ema', period: 20, color: '#facc15', enabled: true },
    { id: 'sma_50', type: 'sma', period: 50, color: '#c084fc', enabled: true },
    { id: 'sma_200', type: 'sma', period: 200, color: '#f97316', enabled: true },
  ],
  show_vwap: true,
  show_levels: true,
  show_owl_volume: true,
  show_bid_ask: true,
  hide_past_labels: true,
  pine_indicators: {
    morales_620: false,
    bb_ss: false,
    uc_ma_gap: false,
    ticker_info: false,
  },
  is_custom: false,
};
let symAvwaps = [];

function getPineFlags() {
  return {
    morales_620: Boolean(indConfig.pine_indicators && indConfig.pine_indicators.morales_620),
    bb_ss: Boolean(indConfig.pine_indicators && indConfig.pine_indicators.bb_ss),
    uc_ma_gap: Boolean(indConfig.pine_indicators && indConfig.pine_indicators.uc_ma_gap),
    ticker_info: Boolean(indConfig.pine_indicators && indConfig.pine_indicators.ticker_info),
  };
}

function renderPineOverlays(pine) {
  const rightDock = el('pineRightDock');
  const infoCard = el('pineTickerInfoCard');
  const p = pine || {};
  currentPinePayload = p;

  if (rightDock) {
    const cards = [];
    // Morales Multi-TF Quality + QQQ 10/20 Traffic-Light Regime + 20-DEMA Swing Trail (equities only)
    if (showMoralesOverlay && !currentSpec.is_future && currentMorales && currentMorales.enabled) {
      const m = currentMorales;
      const qr = m.qqq_regime || {};
      const sg = m.swing_guide || {};
      const d = currentSpec.price_decimals ?? 2;
      const gradeCls = m.grade === 'A+' ? 'aplus' : (m.grade === 'A' ? 'a' : (m.grade === 'CAUTION' ? 'caution' : 'b'));
      const pmPill = m.afternoon_window ? `<span class="morales-pm-pill" title="Afternoon 14:00–16:00 ET hold window (+1.18R, PF 1.90)">PM 2–4</span>` : '';
      const rsCol = (m.rs_rating || 0) >= 90 ? '#fef08a' : ((m.rs_rating || 0) >= 80 ? '#4ade80' : '#cbd5e1');
      const rsTxt = m.rs_rating != null ? (m.rs_rating >= 85 ? `Leader (${m.rs_rating})` : (m.rs_rating < 50 ? `Weak (${m.rs_rating})` : `RS ${m.rs_rating}`)) : 'RS —';
      const stgTxt = m.is_ipo
        ? '<span style="color:#f472b6;font-weight:800">New IPO</span>'
        : (m.stage2_ok ? '<span style="color:#4ade80">Uptrend ✓</span>' : '<span style="color:#f87171">Downtrend ✗</span>');
      const qqqMap = { PULLBACK: 'QQQ Pullback — Prime Buys', BULL: 'QQQ Uptrend', CHOP: 'QQQ Chop — Tight Stops', BEAR: 'QQQ Downtrend — Caution' };
      const qqqLbl = qqqMap[qr.state] || qr.label || 'QQQ';
      const qqqTip = `QQQ ${qr.close ?? '—'} | 10S ${qr.sma10 ?? '—'} · 20S ${qr.sma20 ?? '—'} · 50S ${qr.sma50 ?? '—'} | Rally day ${qr.rally_days ?? 0} (${qr.dist_10d_pct ?? 0}% vs 10S) — ${qr.detail || ''}`;
      const p360 = m.plan_360 || {};
      const luk = m.luk_metrics || {};
      const plainBiasMap = {
        LONG: 'Buy Watch',
        SHORT: 'Short Watch',
        'TWO-WAY': 'Long or Short',
        'EXTENDED / DTSS': 'Too High — Short Watch',
        WAIT: 'Wait',
      };
      const biasPlain = plainBiasMap[p360.bias_360] || p360.bias_360 || 'Wait';
      const prettyAnchor = (lbl) => String(lbl || '—')
        .replace('10-DMA', '1D 10 SMA')
        .replace('20-DEMA', '1D 20 EMA')
        .replace('50-DMA', '1D 50 SMA')
        .replace('6-EMA', '1D 6 EMA');
      const tags = (m.owl_tags || []).slice(0, 5);
      const tagMap = {
        'Light-Vol PB': 'Light vol dip',
        'Big-Cap VDU': 'Quiet vol (VDU)',
        'VDU': 'Quiet vol (VDU)',
        'PP_STALL': 'Stalled pop',
        'DTSS': 'Failed at high',
        'DTSS Watch': 'Near prior high',
      };
      const tagRowHtml = tags.length
        ? `<div class="owl-tag-row">${tags.map((t) => {
            const cls = /DTSS|Flip|Res|Century|STALL/i.test(t) ? 'short' : (/VDU|Light/i.test(t) ? 'vdu' : '');
            const pretty = tagMap[t] || t;
            return `<span class="owl-chip ${cls}" title="Raw signal: ${t}">${pretty}</span>`;
          }).join('')}</div>`
        : '';
      const invBtn = p360.inverse_proxy
        ? `<button type="button" class="inv-proxy-btn" data-inv-sym="${p360.inverse_proxy}" title="Click to switch chart to inverse ETF ${p360.inverse_proxy} instead of shorting ${activeSymbol}">Buy ${p360.inverse_proxy}</button>`
        : '';
      const supLbl = prettyAnchor(p360.long_anchor);
      const rule3Tag = p360.long_dist_pct != null
        ? (p360.within_3pct_rule
            ? `<span style="color:#4ade80" title="Within 3% of daily support — tight Gil stop allowed">Buy zone ✓</span>`
            : `<span style="color:#fbbf24" title="More than 3% above daily support — wait for a pullback before buying">Too far (+${p360.long_dist_pct.toFixed(1)}%)</span>`)
        : '';
      // Clearly distinguish BELOW-price breakdown flip vs ABOVE-price overhead resistance!
      const refNow = Number(m.last_price || 0);
      const sfPx = p360.short_flip_px != null ? Number(p360.short_flip_px) : null;
      const sfRawLbl = String(p360.short_flip_lbl || '');
      const isBreakdown = sfRawLbl.startsWith('<') || (sfPx != null && refNow > 0 && sfPx < refNow * 0.995);
      let shortRowText = '—';
      let shortRowTip = 'No nearby short trigger';
      if (sfPx != null) {
        if (isBreakdown) {
          shortRowText = `Short if breaks &lt; ${sfPx.toFixed(d)}`;
          shortRowTip = `Breakdown trigger below ${sfRawLbl.replace(/^</, '')} (${sfPx.toFixed(d)}) — NOT overhead resistance.`;
        } else {
          shortRowText = `Resistance short: ${sfPx.toFixed(d)}`;
          shortRowTip = `Overhead resistance / prior high (${sfRawLbl} @ ${sfPx.toFixed(d)}) — watch for rejection here.`;
        }
      }
      const w9Tip = luk.weekly_ema9 != null
        ? `Weekly 9 EMA is ${Number(luk.weekly_ema9).toFixed(d)} (${luk.dist_w9_pct >= 0 ? '+' : ''}${Number(luk.dist_w9_pct || 0).toFixed(1)}% away)`
        : 'Weekly 9 EMA unavailable';
      const w9Txt = luk.weekly_air_gap
        ? `<span style="color:#f87171;font-weight:800" title="${w9Tip}">⚠ Far above weekly</span>`
        : `<span style="color:var(--text-muted)" title="${w9Tip}">Weekly OK</span>`;
      const chopRate = luk.chop_uc_rate_20d != null ? Number(luk.chop_uc_rate_20d) : null;
      const chopTip = chopRate != null
        ? `Whipsawed prior day's low ${chopRate.toFixed(0)}% of last 20 days (under 35% = smooth, tight stops hold better)`
        : 'Insufficient history for chop check';
      const chopTxt = chopRate != null
        ? (luk.is_choppy
            ? `<span style="color:#f87171;font-weight:800" title="${chopTip}">Choppy — avoid longs ⚠</span>`
            : `<span style="color:#4ade80;font-weight:700" title="${chopTip}">Smooth ✓</span>`)
        : '';
      let ucHtml = '<span class="morales-uc-watch">No daily dip yet</span>';
      if (m.multi_slice_warn) {
        ucHtml = `<span class="morales-uc-slice">⚠ Slicing ${(m.undercut_hits || []).join(' + ')} — skip</span>`;
      } else if (m.clean_1_of_1) {
        ucHtml = `<span class="morales-uc-clean">✓ Clean dip under ${(m.undercut_hits || []).join(' ')}</span>`;
      }
      const trailHtml = sg.ema20_armed
        ? `<span style="color:#fb7185;font-weight:800" title="Yesterday closed below Daily 20 EMA — exit if price breaks below yesterday's low">⚠ Exit if &lt; ${Number(sg.ema20_viol_px || 0).toFixed(d)}</span>`
        : `<span style="color:#cbd5e1" title="Daily 20 EMA baseline">20E safe ${sg.ema20 != null ? Number(sg.ema20).toFixed(d) : '—'}</span>`;
      const e9Note = sg.ema9_armed
        ? `<span style="color:#fbbf24" title="Yesterday closed below Daily 9 EMA">9E &lt; ${Number(sg.ema9_viol_px || 0).toFixed(d)}</span>`
        : `<span style="color:#a5b4fc" title="Daily 9 EMA trailing reference">Trail 9E ${sg.ema9 != null ? Number(sg.ema9).toFixed(d) : '—'}</span>`;
      const reSt = getReentryState(activeSymbol);
      const macdBull = Boolean(p.morales_620 && p.morales_620.latest && p.morales_620.latest.macd_bull);
      const reCls = reSt ? (macdBull ? 'triggered' : 'armed') : '';
      const reTxt = reSt
        ? (macdBull ? `↻ RE-ENTRY NOW (5m Turned Up)` : `↻ Re-Entry Armed @ ${Number(reSt.price || 0).toFixed(d)}`)
        : '↻ Arm 1 Re-Entry';
      const exitStyleTxt = qr.exit_style ? `<div class="morales-row" style="color:#cbd5e1;font-size:8.2px;"><span>Plan: ${qr.exit_style}</span></div>` : '';
      cards.push(`
        <div class="pine-card morales-card" id="moralesCard">
          <div class="pine-card-hdr">
            <span>Daily Plan · <b class="fp-bias-${String(p360.bias_360 || 'WAIT').split(' ')[0]}">${biasPlain}</b></span>
            <span style="display:flex;align-items:center;gap:3px;">${pmPill}<span class="morales-grade morales-grade-${gradeCls}">${m.grade || 'B'}</span></span>
          </div>
          <div class="morales-row">
            <span style="font-weight:800;color:${rsCol}" title="Relative Strength score vs market (1–99)">${rsTxt}</span>
            <span>${stgTxt}</span>
            <span class="qqq-pill qqq-pill-${qr.tone || 'warn'}" title="${qqqTip}">${qqqLbl}</span>
          </div>
          ${tagRowHtml}
          <div class="morales-row" title="Daily chart moving average (may differ from intraday 5m chart MAs!) — buy within 3% for tight stop"><span>Support (<b>${supLbl}</b>): ${p360.long_anchor_px != null ? Number(p360.long_anchor_px).toFixed(d) : '—'}</span>${rule3Tag}</div>
          <div class="morales-row" title="${shortRowTip}"><span>${shortRowText}</span>${invBtn}</div>
          <div class="morales-row">${ucHtml}</div>
          <div class="morales-row">${w9Txt}${chopTxt}</div>
          <div class="morales-row">${trailHtml}${e9Note}</div>
          ${exitStyleTxt}
          <button type="button" id="moralesReentryBtn" class="morales-reentry-btn ${reCls}" title="If stopped out today, arm 1 re-entry when 5m momentum turns back up">${reTxt}</button>
        </div>
      `);
    }
    if (p.bb_ss && p.bb_ss.enabled) {
      const bb = p.bb_ss;
      const lat = bb.latest || {};
      const trendCol = lat.trend === 'LONG' ? '#4ade80' : '#f87171';
      const ssTag = lat.ss_label ? `<span class="pine-uc-badge on">${lat.ss_label}</span>` : '';
      const armTag = lat.armed ? `<span class="pine-uc-badge warn">ARMED</span>` : '';
      const rowsHtml = (bb.grid || []).map((r) => {
        const cls = r.state === 'EX_OS' ? 'pine-rsi-exos'
          : (r.state === 'OS' ? 'pine-rsi-os'
          : (r.state === 'EX_OB' ? 'pine-rsi-exob'
          : (r.state === 'OB' ? 'pine-rsi-ob' : '')));
        const rsiStr = r.rsi != null ? r.rsi.toFixed(1) : '—';
        const lvlStr = (r.state === 'OS' || r.state === 'EX_OS' || r.pos_px != null) && r.pos_px != null ? `pOS ${Number(r.pos_px).toFixed(2)}` : '';
        return `<tr><td>${r.tf}</td><td class="${cls}">${rsiStr}</td><td style="color:var(--text-muted);font-size:8.5px;">${lvlStr}</td></tr>`;
      }).join('');
      cards.push(`
        <div class="pine-card">
          <div class="pine-card-hdr">
            <span>BB-MTF · <b style="color:${trendCol}">${lat.trend || '—'}</b></span>
            <span>${ssTag}${armTag}</span>
          </div>
          <table class="pine-rsi-table">${rowsHtml}</table>
        </div>
      `);
    }
    if (p.uc_ma_gap && p.uc_ma_gap.enabled) {
      const lat = p.uc_ma_gap.latest || {};
      const md = lat.ma_details || {};
      const maBadges = ['ema10', 'ema20', 'sma50'].map((k) => {
        const d = md[k] || {};
        const lbl = k === 'ema10' ? '10E' : (k === 'ema20' ? '20E' : '50S');
        const cls = d.triggered ? 'on' : (d.eligible ? 'warn' : '');
        return `<span class="pine-uc-badge ${cls}" title="Consec closes above: ${d.consec_above || 0}">${lbl} ${d.consec_above || 0}d</span>`;
      }).join(' ');
      const distStr = lat.dist_50sma_atr != null ? `${lat.dist_50sma_atr > 0 ? '+' : ''}${lat.dist_50sma_atr.toFixed(2)} ATR` : '—';
      const distCls = lat.ext_ok === false ? 'warn' : '';
      cards.push(`
        <div class="pine-card">
          <div class="pine-card-hdr">
            <span>UC MA + Gaps</span>
            <span class="pine-uc-badge ${distCls}">${distStr}</span>
          </div>
          <div style="display:flex;gap:3px;flex-wrap:wrap;margin-bottom:3px;">${maBadges}</div>
          <div style="display:flex;justify-content:space-between;font-size:8.8px;color:var(--text-muted);">
            <span>Sup: <b style="color:#4ade80">${lat.active_support || 0}</b></span>
            <span>Unt: <b style="color:#cbd5e1">${lat.active_untested || 0}</b></span>
            <span>Res: <b style="color:#f87171">${lat.active_resistance || 0}</b></span>
          </div>
        </div>
      `);
    }
    if (p.morales_620 && p.morales_620.enabled) {
      const lat = p.morales_620.latest || {};
      const tCol = lat.bull_trend ? '#4ade80' : '#f87171';
      cards.push(`
        <div class="pine-card">
          <div class="pine-card-hdr">
            <span>620 Setup</span>
            <b style="color:${tCol}">${lat.bull_trend ? 'BULL' : 'BEAR'}</b>
          </div>
          <div style="display:flex;justify-content:space-between;gap:8px;font-size:9px;">
            <span style="color:var(--text-muted)">MACD: <b style="color:${(lat.hist || 0) >= 0 ? '#4ade80' : '#f87171'}">${lat.hist != null ? lat.hist.toFixed(3) : '—'}</b></span>
            <span style="white-space:nowrap;">${lat.last_signal || 'Neutral'}</span>
          </div>
        </div>
      `);
    }
    rightDock.innerHTML = cards.join('');
    rightDock.querySelectorAll('button[data-inv-sym]').forEach((b) => {
      b.addEventListener('click', (e) => {
        e.stopPropagation();
        loadSymbol(b.dataset.invSym);
      });
    });
    const reBtn = el('moralesReentryBtn');
    if (reBtn) {
      reBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        const cur = getReentryState(activeSymbol);
        if (cur) {
          setReentryState(activeSymbol, null);
          showToast(`Cleared Max-1 Re-Entry arm for ${activeSymbol}`, 'ok');
        } else {
          const q = quotesMap.get(activeSymbol) || {};
          const px = Number((currentMorales && currentMorales.session_low) || q.low || q.last || 0);
          setReentryState(activeSymbol, { armed: true, price: px });
          showToast(`Max-1 Re-Entry armed for ${activeSymbol} @ ${px.toFixed(currentSpec.price_decimals ?? 2)} (watches 5m MACD 620+)`, 'warn');
        }
        renderPineOverlays(currentPinePayload);
      });
    }
    syncReentryBanner();
  }

  if (infoCard) {
    if (p.ticker_info && p.ticker_info.enabled && Array.isArray(p.ticker_info.rows)) {
      const rows = p.ticker_info.rows.map((r) => `
        <span class="pine-info-k">${r.k}</span>
        <span class="pine-info-v ${r.tone || ''}">${r.v}</span>
      `).join('');
      infoCard.innerHTML = `
        <div class="pine-card-hdr"><span>${p.ticker_info.symbol || activeSymbol} · Swing Data</span></div>
        <div class="pine-info-grid">${rows}</div>
      `;
      infoCard.classList.remove('hidden');
    } else {
      infoCard.innerHTML = '';
      infoCard.classList.add('hidden');
    }
  }
}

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
  for (const pl of meta.pineLines || []) {
    const val = (v.pineLines && v.pineLines[pl.id] != null) ? v.pineLines[pl.id] : null;
    html.push(`<span class="leg-item"><span class="leg-dot" style="background:${pl.color}"></span><span style="color:${pl.color}">${pl.label}</span> <span>${fmt(val)}</span></span>`);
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
function showToast(msg, kind = '', onClick = null, action = null) {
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
  const x = document.createElement('button');
  x.type = 'button';
  x.className = 'toast-close';
  x.textContent = '×';
  x.setAttribute('aria-label', 'Dismiss');
  x.addEventListener('click', hideToast);
  t.appendChild(x);
  t.className = `toast show ${kind}`;
  showToast._kind = kind;
  scheduleHide(action ? 7000 : (kind === 'err' ? 12000 : (kind === 'warn' ? 8000 : 4500)));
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

function computeClientAtr14(bars, length = 14) {
  if (!Array.isArray(bars) || bars.length < 2) return null;
  const trs = [];
  for (let i = 1; i < bars.length; i++) {
    const h = Number(bars[i].high);
    const l = Number(bars[i].low);
    const pc = Number(bars[i - 1].close);
    if (!Number.isFinite(h) || !Number.isFinite(l) || !Number.isFinite(pc)) continue;
    trs.push(Math.max(h - l, Math.abs(h - pc), Math.abs(l - pc)));
  }
  if (!trs.length) return null;
  if (trs.length < length) {
    const avg = trs.reduce((a, b) => a + b, 0) / trs.length;
    return avg > 0 ? avg : null;
  }
  let atr = trs.slice(0, length).reduce((a, b) => a + b, 0) / length;
  for (let i = length; i < trs.length; i++) {
    atr = (atr * (length - 1) + trs[i]) / length;
  }
  return atr > 0 ? atr : null;
}

function getActiveAtr14() {
  if (currentTfAtr14 != null && currentTfAtr14 > 0) return currentTfAtr14;
  return computeClientAtr14(chart.bars, 14);
}

function getStopParams() {
  const mode = (el('stopModeSelect') && el('stopModeSelect').value) || 'atr';
  const rawVal = Number(el('stopValInput') && el('stopValInput').value);
  const val = (Number.isFinite(rawVal) && rawVal > 0) ? rawVal : (stopDefaultsByMode[mode] ?? 1.0);
  return { mode, val };
}

function getEffectiveSessionLow() {
  const q = quotesMap.get(activeSymbol) || {};
  const cands = [
    Number(q.low || 0),
    Number((currentMorales && currentMorales.session_low) || 0),
    Number((chart && chart.levels && chart.levels.LOD) || 0),
  ].filter((x) => x > 0);
  return cands.length ? Math.min(...cands) : 0;
}

function getEffectiveSessionHigh() {
  const q = quotesMap.get(activeSymbol) || {};
  const cands = [
    Number(q.high || 0),
    Number((currentMorales && currentMorales.session_high) || 0),
    Number((chart && chart.levels && chart.levels.HOD) || 0),
  ].filter((x) => x > 0);
  return cands.length ? Math.max(...cands) : 0;
}

function computeStopDistance(entryPrice) {
  const mt = currentSpec.min_tick || 0.01;
  const dec = currentSpec.price_decimals ?? 2;
  const q = quotesMap.get(activeSymbol) || {};
  const ref = (entryPrice && entryPrice > 0)
    ? entryPrice
    : (Number(q.last || 0) || Number(currentSpec.base_price || 100));
  const { mode, val } = getStopParams();
  let raw = mt;
  if (mode === 'uc_low') {
    const sessLo = getEffectiveSessionLow() || (ref * 0.985);
    const stopPx = sessLo * (1.0 - val / 100.0);
    const rawDist = ref - stopPx;
    raw = Math.max(ref * 0.01, Math.min(ref * 0.05, rawDist));
  } else if (mode === 'atr') {
    const atr = getActiveAtr14();
    raw = (atr && atr > 0) ? (atr * val) : (ref * 0.01 * val);
  } else if (mode === 'pct') {
    raw = ref * (val / 100.0);
  } else {
    raw = val;
  }
  const clamped = Math.max(mt, raw);
  return Number((Math.round(clamped / mt) * mt).toFixed(dec));
}

function renderStopDistHint() {
  const hint = el('stopDistHint');
  const lblTxt = el('stopValLabelText');
  if (!hint) return;
  const { mode, val } = getStopParams();
  const dec = currentSpec.price_decimals ?? 2;
  const q = quotesMap.get(activeSymbol) || {};
  const ref = Number(q.last || 0) || Number(currentSpec.base_price || 100);
  const dist = computeStopDistance(ref);
  const pct = ref > 0 ? (dist / ref) * 100 : 0;
  if (mode === 'uc_low') {
    if (lblTxt) lblTxt.textContent = 'UC Buf %';
    const sessLo = getEffectiveSessionLow() || (ref * 0.985);
    const rawDist = ref - sessLo * (1.0 - val / 100.0);
    const tag = rawDist < ref * 0.01 ? ' [1% flr]' : (rawDist > ref * 0.05 ? ' [⚠ 5% cap]' : '');
    hint.textContent = `SL: ${(ref - dist).toFixed(dec)} (${pct.toFixed(2)}%${tag})`;
  } else if (mode === 'atr') {
    const atr = getActiveAtr14();
    if (lblTxt) lblTxt.textContent = 'ATR Mult';
    hint.textContent = (atr && atr > 0)
      ? `SL: ${val}× ${activeTf} ATR = ${dist.toFixed(dec)} pts (${pct.toFixed(2)}%)`
      : `SL: ${val}× ~1% fb = ${dist.toFixed(dec)} pts`;
  } else if (mode === 'pct') {
    if (lblTxt) lblTxt.textContent = 'SL (%)';
    hint.textContent = `SL: ${val}% = ${dist.toFixed(dec)} pts`;
  } else {
    if (lblTxt) lblTxt.textContent = 'SL (Pts/$)';
    hint.textContent = `SL: ${dist.toFixed(dec)} pts (${pct.toFixed(2)}%)`;
  }
  renderAdrGauge(ref, dist);
}

function renderAdrGauge(ref, stopDist) {
  const lodEl = el('adrLodTxt');
  const hodEl = el('adrHodTxt');
  const slEl = el('adrSlTxt');
  if (!lodEl || !hodEl || !slEl) return;
  const luk = (currentMorales && currentMorales.enabled && currentMorales.luk_metrics) ? currentMorales.luk_metrics : null;
  const adrPts = luk && Number(luk.adr14_pts) > 0 ? Number(luk.adr14_pts) : 0;
  if (!adrPts || currentSpec.is_future) {
    lodEl.textContent = 'From Low: —'; lodEl.className = '';
    hodEl.textContent = 'From High: —'; hodEl.className = '';
    slEl.textContent = 'Stop Size: —'; slEl.className = '';
    return;
  }
  const sLo = getEffectiveSessionLow();
  const sHi = getEffectiveSessionHigh();
  const lodAdr = (sLo && sLo > 0 && ref > 0) ? Math.max(0, (ref - sLo) / adrPts) : null;
  const hodAdr = (sHi && sHi > 0 && ref > 0) ? Math.max(0, (sHi - ref) / adrPts) : null;
  const slAdr = stopDist > 0 ? stopDist / adrPts : null;
  const tier = (v) => (v == null ? '' : (v <= 0.5 ? 'adr-ok' : (v <= 0.75 ? 'adr-warn' : 'adr-err')));
  const lodWord = (v) => (v == null ? '' : (v <= 0.5 ? 'Good buy zone' : (v <= 0.75 ? 'Stretched' : 'Chasing — too high')));
  const hodWord = (v) => (v == null ? '' : (v <= 0.5 ? 'Tight short zone' : (v <= 0.75 ? 'Stretched' : 'Far from high')));
  const slWord = (v) => (v == null ? '' : (v <= 0.5 ? 'OK' : 'Wide stop ⚠'));
  lodEl.textContent = lodAdr != null ? `From Low: ${lodAdr.toFixed(2)} ADR (${lodWord(lodAdr)})` : 'From Low: —';
  lodEl.className = tier(lodAdr);
  hodEl.textContent = hodAdr != null ? `From High: ${hodAdr.toFixed(2)} ADR (${hodWord(hodAdr)})` : 'From High: —';
  hodEl.className = tier(hodAdr);
  slEl.textContent = slAdr != null ? `Stop Size: ${slAdr.toFixed(2)} ADR (${slWord(slAdr)})` : 'Stop Size: —';
  slEl.className = tier(slAdr);
}

function renderCanaryBanner() {
  const b = el('canaryBanner');
  const txt = el('canaryText');
  if (!b || !txt) return;
  if (sessionStopouts >= 3) {
    txt.textContent = `⚠ ${sessionStopouts} Stop-Outs Today — Chop / Top Risk, Slow Down`;
    b.classList.remove('hidden');
  } else if (sessionStopouts > 0) {
    txt.textContent = `Stop-Outs Today: ${sessionStopouts}/3`;
    b.classList.remove('hidden');
  } else {
    b.classList.add('hidden');
  }
}

function syncPresetHighlight(val) {
  el('presetRow').querySelectorAll('button[data-risk]').forEach((b) => {
    b.classList.toggle('btn-active', Number(b.dataset.risk) === Number(val));
  });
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
  const capChk = el('maxPosCapChk');
  const maxPct = el('maxPosPctInput') ? Number(el('maxPosPctInput').value) : Number(riskConfig.max_pos_pct || 25);
  const acctEq = el('acctEqInput') ? Number(el('acctEqInput').value) : Number(riskConfig.account_equity_usd || 100000);
  const capOn = capChk ? Boolean(capChk.checked) : Boolean(riskConfig.max_pos_cap_enabled !== false);
  if (!currentSpec.is_future && capOn && entry > 0 && acctEq > 0 && maxPct > 0) {
    const pCap = Math.max(1, Math.floor((acctEq * (maxPct / 100.0)) / (entry * mult)));
    if (pCap < maxQ) { maxQ = pCap; capReason = `${maxPct}% eq cap`; }
  }
  const perUnit = dist * mult;
  let qty = fixedQty;
  let capped = false;
  if (mode === 'risk') {
    const raw = perUnit > 0 ? Math.floor((riskUsd / perUnit) + 1e-9) : 0;
    capped = raw > maxQ;
    qty = Math.min(maxQ, Math.max(0, raw));
  }
  const effectiveSplit = Boolean(split) && qty >= 2;
  const overBudget = mode === 'risk' && qty < 1;
  const splitDowngraded = mode === 'risk' && Boolean(split) && qty === 1;
  return {
    qty,
    capped,
    capReason,
    perUnit,
    effectiveSplit,
    overBudget,
    splitDowngraded,
    riskBudget: riskUsd,
    risk: dist * qty * mult,
    notional: qty * entry * mult,
    stopTicks: Math.round(dist / (currentSpec.min_tick || 0.01)),
    stopPts: dist,
  };
}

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

function orderTypeToEntryMode(otype, defaultMode) {
  const ot = String(otype || 'LMT').toUpperCase();
  if (ot === 'MKT') return 'mkt';
  if (ot === 'STP') return 'stp';
  if (ot === 'STP LMT') return 'stp_lmt';
  return defaultMode;
}

function updateEntryButtonsForType() {
  const ot = (el('entryOrderTypeSelect') && el('entryOrderTypeSelect').value) || 'LMT';
  const buyBtn = el('buyAskBtn');
  const sellBtn = el('sellBidBtn');
  if (!buyBtn || !sellBtn) return;
  if (ot === 'MKT') {
    buyBtn.textContent = 'BUY Lift (MKT)';
    sellBtn.textContent = 'SELL Hit (MKT)';
  } else if (ot === 'STP') {
    buyBtn.textContent = 'BUY Stop (STP)';
    sellBtn.textContent = 'SELL Stop (STP)';
  } else if (ot === 'STP LMT') {
    buyBtn.textContent = 'BUY StpLmt';
    sellBtn.textContent = 'SELL StpLmt';
  } else {
    buyBtn.textContent = 'BUY Ask+Off (LMT)';
    sellBtn.textContent = 'SELL Bid−Off (LMT)';
  }
}

function fmtSignedUsd(val) {
  const n = Number(val || 0);
  return `${n >= 0 ? '+' : '-'}$${Math.abs(n).toFixed(2)}`;
}

function computeOrderRowPnl(o, allOrders) {
  const px = o.order_type === 'STP' ? o.stop_price : (o.limit_price || o.stop_price);
  if (!(px > 0)) return null;
  const role = String(o.role || '').toUpperCase();
  const pos = positionsMap.get(activeSymbol);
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
  const mult = Number(currentSpec.multiplier || 1.0);
  const pnl = (Number(px) - ref) * dir * Number(o.qty || 0) * mult;
  return { pnl, text: fmtSignedUsd(pnl) };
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
    const mult = Number(currentSpec.multiplier || 1.0);
    const r1 = Math.abs(p.tp1_price - p.entry_price) * sz.qty * mult * (sz.effectiveSplit ? 0.5 : 1.0);
    const r2 = sz.effectiveSplit ? Math.abs(p.tp2_price - p.entry_price) * sz.qty * mult * 0.5 : 0;
    Object.assign(p, {
      qty: sz.qty,
      capped: sz.capped,
      capReason: sz.capReason,
      perUnit: sz.perUnit,
      effectiveSplit: sz.effectiveSplit,
      overBudget: sz.overBudget,
      splitDowngraded: sz.splitDowngraded,
      riskBudget: sz.riskBudget,
      risk: sz.risk,
      notional: sz.notional,
      stopTicks: sz.stopTicks,
      stopPts: sz.stopPts,
      reward1_dollars: r1,
      reward2_dollars: r2,
    });
  } else {
    p.qty = Math.max(1, Number(el('fixedQtyInput').value) || 1);
    p.effectiveSplit = false;
    p.overBudget = false;
    p.splitDowngraded = false;
    p.riskBudget = 0;
    p.notional = p.qty * p.entry_price * (currentSpec.multiplier || 1);
    p.risk = 0;
  }

  chart.preview = p;
  el('previewCard').classList.remove('hidden');
  el('prevTitle').textContent = `${p.action} ${p.qty} ${activeSymbol} · ${formatOrderTypeTag(p.order_type, p.action)}`;
  el('prevTitle').style.color = p.overBudget ? '#f87171' : (isBuy ? '#4ade80' : '#f87171');
  const prevOtSel = el('prevOrderTypeSelect');
  if (prevOtSel) {
    const mktOpt = prevOtSel.querySelector('option[value="MKT"]');
    if (mktOpt) mktOpt.textContent = isBuy ? 'Market (Lift)' : 'Market (Hit)';
    prevOtSel.value = p.order_type || 'LMT';
  }
  const tpRef = p.effectiveSplit ? p.tp2_price : p.tp1_price;
  const rr = (p.attach_bracket && Math.abs(p.entry_price - p.stop_price) > 0)
    ? (Math.abs(tpRef - p.entry_price) / Math.abs(p.entry_price - p.stop_price)).toFixed(2) : '—';
  el('prevRR').textContent = p.attach_bracket ? `R:R ${rr}` : 'NAKED';
  const qtyDisplay = p.overBudget
    ? `<span style="color:#f87171">0 — 1 u costs $${Number(p.perUnit || 0).toFixed(2)} &gt; $${Number(p.riskBudget || 0).toFixed(0)} budget</span>`
    : `${p.qty}${p.capped ? ` (${p.capReason})` : ''}${p.perUnit ? ` ($${p.perUnit.toFixed(2)}/u)` : ''}`;
  const rows = [
    ['Type', formatOrderTypeLong(p.order_type, p.action)],
    ['Entry', p.order_type === 'MKT' ? `MKT (~${p.entry_price.toFixed(dec)})` : p.entry_price.toFixed(dec)],
    ['Qty', qtyDisplay],
    ['Notional', `$${Math.round(p.notional).toLocaleString()}`],
  ];
  if (p.overBudget) {
    rows.push(['Action', '<span style="color:#f87171">Tighten SL, raise $ Risk, smaller contract, or Fixed Qty</span>']);
  }
  if (p.attach_bracket) {
    rows.push(['Stop-Loss', `${p.stop_price.toFixed(dec)} (${Number(p.stopPts || 0).toFixed(dec)} pts · -$${p.risk.toFixed(2)})`]);
    if (p.effectiveSplit) {
      rows.push(['TP1 / TP2', `${p.tp1_price.toFixed(dec)} (+$${Number(p.reward1_dollars || 0).toFixed(0)}) / ${p.tp2_price.toFixed(dec)} (+$${Number(p.reward2_dollars || 0).toFixed(0)})`]);
    } else if (p.splitDowngraded) {
      rows.push(['TP (100% · 1 u, no split)', `${p.tp1_price.toFixed(dec)} (+$${Number(p.reward1_dollars || 0).toFixed(2)})`]);
    } else {
      rows.push(['TP', `${p.tp1_price.toFixed(dec)} (+$${Number(p.reward1_dollars || 0).toFixed(2)})`]);
    }
  }
  const adpVal = (el('adaptiveSelect') && el('adaptiveSelect').value) || 'Off';
  if (adpVal !== 'Off') {
    rows.push(['Adaptive', `${adpVal} (${currentSpec.is_future ? 'bypassed on Fut' : 'Eq SMART'})`]);
  }
  el('prevRows').innerHTML = rows.map(([k, v]) => `<span style="color:var(--text-muted)">${k}</span><span style="text-align:right;font-weight:700">${v}</span>`).join('');
  const sendBtn = el('prevSendBtn');
  if (sendBtn) {
    sendBtn.disabled = Boolean(p.overBudget);
    sendBtn.textContent = p.overBudget ? `✕ Risk > $${Number(p.riskBudget || 0).toFixed(0)}` : '✓ SEND [Enter]';
  }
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
  const stopDist = computeStopDistance(entry);
  const { mode: stopMode, val: stopVal } = getStopParams();
  const initType = entryMode === 'mkt' ? 'MKT' : (entryMode === 'stp' ? 'STP' : (entryMode === 'stp_lmt' ? 'STP LMT' : 'LMT'));
  preview = {
    action,
    entry_mode: entryMode,
    order_type: initType,
    entry_price: entry,
    stop_price: customStop != null ? customStop : (isBuy ? entry - stopDist : entry + stopDist),
    stop_mode: customStop != null ? 'custom' : stopMode,
    stop_value: customStop != null ? null : stopVal,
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
  if (p.overBudget || p.qty < 1) {
    showToast(
      `Blocked: 1 ${activeSymbol} costs $${Number(p.perUnit || 0).toFixed(2)} > $${Number(p.riskBudget || 0).toFixed(0)} risk budget`,
      'err',
    );
    return;
  }
  const effMode = orderTypeToEntryMode(p.order_type, 'lmt');
  const useSplit = Boolean(p.effectiveSplit);
  const res = await apiPost('/api/order/das-entry', {
    symbol: activeSymbol,
    action: p.action,
    entry_mode: effMode,
    entry_price: p.order_type === 'MKT' ? null : p.entry_price,
    stop_price: p.attach_bracket ? p.stop_price : null,
    stop_mode: (p.attach_bracket && p.stop_mode && p.stop_mode !== 'custom') ? p.stop_mode : null,
    stop_value: (p.attach_bracket && p.stop_mode !== 'custom') ? (p.stop_value ?? null) : null,
    tp1_price: p.attach_bracket ? p.tp1_price : null,
    tp2_price: (p.attach_bracket && useSplit) ? p.tp2_price : null,
    qty: p.qty,
    attach_bracket: p.attach_bracket,
    split_bracket: useSplit,
    tif: el('tifSelect').value || 'DAY',
    adaptive: (el('adaptiveSelect') && el('adaptiveSelect').value) || 'Off',
    override_fat_finger: Boolean(el('overrideFarChk').checked),
  });
  if (res) {
    if (res.orders) for (const o of res.orders) ordersMap.set(o.order_id, o);
    if (res.order) ordersMap.set(res.order.order_id, res.order);
    syncOrders();
    showToast(`${p.action} ${p.qty} ${activeSymbol} (${formatOrderTypeTag(p.order_type, p.action)}) submitted`, 'ok');
    clearPreview();
  }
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
    symbol: o.symbol || activeSymbol,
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
  const st = pruneUndoStack(activeSymbol);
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
  const st = orderUndoStacks.get(activeSymbol) || [];
  let entry = null;
  while (st.length) {
    const cand = st.pop();
    const alive = cand.items.filter((it) => isOrderStillOpen(it.order_id));
    if (alive.length) {
      entry = { ...cand, items: alive };
      break;
    }
  }
  orderUndoStacks.set(activeSymbol, st);
  syncUndoBtn();
  if (!entry) {
    showToast('Nothing to undo — order already filled or cancelled', 'warn');
    return;
  }
  const modifications = entry.items.map((it) => {
    const cur = ordersMap.get(it.order_id);
    const mod = { order_id: it.order_id, symbol: it.symbol || activeSymbol, client_id: it.client_id };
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
    syncOrders();
    showToast(`Undone: ${entry.label}`, 'ok');
  } else {
    const sy = await apiPost('/api/orders/sync', {});
    if (sy && sy.orders) {
      ordersMap.clear();
      for (const o of sy.orders) ordersMap.set(o.order_id, o);
      syncOrders();
    }
  }
}

async function modifyOrdersBatch(orders, newPrice) {
  const prevItems = orders.map(snapshotOrderForUndo);
  const prevPx0 = prevItems.length
    ? (prevItems[0].order_type === 'STP' ? prevItems[0].stop_price : (prevItems[0].limit_price ?? prevItems[0].stop_price))
    : null;
  const modifications = orders.map((o) => {
    const it = { order_id: o.order_id, symbol: activeSymbol, client_id: o.client_id };
    if (o.order_type === 'STP') it.new_stop_price = newPrice;
    else if (o.order_type === 'STP LMT') { it.new_price = newPrice; it.new_stop_price = newPrice; }
    else it.new_price = newPrice;
    return it;
  });
  const res = await apiPost('/api/order/modify-batch', { modifications });
  if (res && res.orders && res.orders.length) {
    for (const o of res.orders) ordersMap.set(o.order_id, o);
    const roleTag = orders.map((o) => o.role).join('+');
    const prevTxt = prevPx0 != null ? Number(prevPx0).toFixed(currentSpec.price_decimals ?? 2) : 'prev';
    pushOrderUndo(activeSymbol, `${roleTag} → ${prevTxt}`, prevItems);
    syncOrders();
    showToast(
      `Moved ${roleTag} → ${Number(newPrice).toFixed(currentSpec.price_decimals ?? 2)}`,
      'ok',
      null,
      { label: 'Undo', onClick: undoLastOrderMove },
    );
  } else {
    const sy = await apiPost('/api/orders/sync', {});
    if (sy && sy.orders) {
      ordersMap.clear();
      for (const o of sy.orders) ordersMap.set(o.order_id, o);
      syncOrders();
    }
  }
}

const fmtBarTime = (tsSec, tf) => {
  const n = Number(tsSec || 0);
  if (!Number.isFinite(n) || n <= 0) return '';
  const dt = new Date(n * 1000);
  const isDaily = tf === '1D' || tf === '1W';
  try {
    if (isDaily) {
      return new Intl.DateTimeFormat('en-US', {
        timeZone: 'UTC', month: 'short', day: '2-digit', year: 'numeric',
      }).format(dt);
    }
    return new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/New_York', month: 'short', day: '2-digit',
      hour: '2-digit', minute: '2-digit', hour12: false,
    }).format(dt) + ' ET';
  } catch {
    return dt.toISOString().slice(0, isDaily ? 10 : 16).replace('T', ' ');
  }
};

function renderHudOhlc(b) {
  const node = el('hudOhlc');
  if (!node || !b) return;
  const d = currentSpec.price_decimals ?? 2;
  const tStr = fmtBarTime(b.time, activeTf);
  const prefix = tStr ? `${tStr} · ` : '';
  node.textContent = `${prefix}O ${Number(b.open).toFixed(d)} H ${Number(b.high).toFixed(d)} L ${Number(b.low).toFixed(d)} C ${Number(b.close).toFixed(d)}`;
}

const chart = new LiveChartEngine(el('chartContainer'), el('orderOverlayCanvas'), {
  onHoverBar: (b, indVals) => {
    renderHudOhlc(b);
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
  renderStopDistHint();
  const ap = positionsMap.get(activeSymbol);
  if (ap && ap.qty !== 0 && ap.avg_cost > 0 && last > 0) {
    ap.market_price = last;
    ap.unrealized_pnl = (last - Number(ap.avg_cost)) * Number(ap.qty) * Number(currentSpec.multiplier || 1.0);
    chart.position = ap;
    const uCol = ap.unrealized_pnl > 0.005 ? '#4ade80' : (ap.unrealized_pnl < -0.005 ? '#f87171' : '#e2e8f0');
    el('pnlText').innerHTML = `Open P&L: <span style="color:${uCol};font-weight:700">${fmtSignedUsd(ap.unrealized_pnl)}</span> | rPnL: ${fmtSignedUsd(ap.realized_pnl || 0)}`;
  }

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
  const renderKey = `${activeWatchlist}|${meta.editable ? 1 : 0}|${rows.map((r) => r.sym).join(',')}`;
  if (renderKey !== lastWlRenderKey) {
    lastWlRenderKey = renderKey;
    body.innerHTML = rows.map((r) => `
      <div class="wl-row" data-sym="${r.sym}">
        <span class="wl-sym"><span>${r.sym}</span><span class="wl-pos-badge hidden" data-f="pos"></span></span>
        <span style="text-align:right" data-f="px">—</span>
        <span style="text-align:right" data-f="pct">+0.00%</span>
        <span style="text-align:right;color:var(--text-muted)" data-f="vol">—</span>
        <button type="button" class="wl-rm" data-rm="${r.sym}" title="${meta.editable ? 'Remove' : 'Read-only list'}" ${meta.editable ? '' : 'style="visibility:hidden"'}>×</button>
      </div>
    `).join('');
  }

  // Patch live quote cells in-place so clicks are NEVER swallowed by innerHTML rebuilds
  const rowNodes = body.children;
  for (let i = 0; i < rows.length && i < rowNodes.length; i++) {
    const r = rows[i];
    const node = rowNodes[i];
    node.classList.toggle('active', r.sym === activeSymbol);
    node.classList.toggle('loading', Boolean(pendingSwitchSym && r.sym === pendingSwitchSym));
    node.title = r.rvol > 0 ? `RVOL ${r.rvol.toFixed(2)}×` : '';

    const pxEl = node.querySelector('[data-f="px"]');
    if (pxEl) {
      if (r.last > 0) pxEl.textContent = r.last.toFixed(2);
      else if (r.mid > 0) pxEl.innerHTML = `<span class="wl-mid" title="Mid quote (no last print yet)">${r.mid.toFixed(2)}</span>`;
      else pxEl.textContent = '—';
    }
    const pctEl = node.querySelector('[data-f="pct"]');
    if (pctEl) {
      pctEl.className = r.pct_chg >= 0 ? 'wl-up' : 'wl-dn';
      pctEl.textContent = `${r.pct_chg >= 0 ? '+' : ''}${r.pct_chg.toFixed(2)}%`;
    }
    const volEl = node.querySelector('[data-f="vol"]');
    if (volEl) {
      const volStr = r.volume >= 1e6 ? `${(r.volume / 1e6).toFixed(1)}M` : (r.volume >= 1e3 ? `${(r.volume / 1e3).toFixed(0)}k` : `${Math.round(r.volume)}`);
      volEl.textContent = r.volume > 0 ? volStr : '—';
    }
    const posBadge = node.querySelector('[data-f="pos"]');
    if (posBadge) {
      const p = positionsMap.get(r.sym);
      const q = p ? Number(p.qty || 0) : 0;
      if (q !== 0) {
        posBadge.textContent = `${q > 0 ? '+' : ''}${q}`;
        posBadge.className = `wl-pos-badge${q < 0 ? ' short' : ''}`;
      } else {
        posBadge.className = 'wl-pos-badge hidden';
      }
    }
  }
}

function syncOrders() {
  const arr = [...ordersMap.values()].filter((o) => o.symbol === activeSymbol && ACTIVE_ORDER_STATUSES.includes(o.status));
  chart.orders = arr;
  syncUndoBtn();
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
    const px = o.order_type === 'STP' ? o.stop_price : (o.limit_price || o.stop_price);
    const choices = orderTypeChoicesForRole(o.role);
    const optsHtml = choices.map((t) => {
      const lbl = t === 'MKT' ? (o.action === 'BUY' ? 'Lift' : 'Hit') : t;
      return `<option value="${t}"${t === o.order_type ? ' selected' : ''}>${lbl}</option>`;
    }).join('');
    const pnlInfo = computeOrderRowPnl(o, arr);
    const pnlCol = pnlInfo ? (pnlInfo.pnl > 0.005 ? '#4ade80' : (pnlInfo.pnl < -0.005 ? '#f87171' : '#cbd5e1')) : '#64748b';
    const pnlHtml = pnlInfo
      ? `<span style="color:${pnlCol};font-weight:700;text-align:right" title="Projected P/L at this order price">${pnlInfo.text}</span>`
      : `<span style="color:#64748b;text-align:right">—</span>`;
    const cid = Number(o.client_id || 0);
    const srcTag = cid === 301 ? ' · BM' : (cid === 0 && o.broker === 'IBKR' ? ' · TWS' : (cid && cid !== 321 ? ` · C${cid}` : ''));
    return `
      <div class="order-item" title="Order #${o.order_id} (${o.broker || 'SIM'}${srcTag})">
        <span style="color:#94a3b8">${o.role}${srcTag ? `<small style="color:#38bdf8">${srcTag.replace(' · ', ' ')}</small>` : ''}</span>
        <span class="${o.action === 'BUY' ? 'wl-up' : 'wl-dn'}" style="font-weight:700">${o.action}</span>
        <span>${o.qty}</span>
        <select class="order-type-sel" data-oid="${o.order_id}" data-cid-owner="${cid}" data-prev="${o.order_type}" data-act="${o.action}" aria-label="Order type for #${o.order_id}" title="Change order type">${optsHtml}</select>
        <span>${px != null ? Number(px).toFixed(d) : 'MKT'}</span>
        ${pnlHtml}
        <button type="button" data-cid="${o.order_id}" data-cid-owner="${cid}" style="padding:0 4px;font-size:10px;">×</button>
      </div>
    `;
  }).join('');
  list.querySelectorAll('select.order-type-sel').forEach((sel) => {
    sel.addEventListener('change', async () => {
      const oid = Number(sel.dataset.oid);
      const curOrd = ordersMap.get(oid);
      const prevSnap = curOrd ? snapshotOrderForUndo(curOrd) : null;
      const ownerCid = sel.dataset.cidOwner !== undefined && sel.dataset.cidOwner !== '' ? Number(sel.dataset.cidOwner) : undefined;
      const prevType = sel.dataset.prev;
      const nextType = sel.value;
      if (nextType === prevType) return;
      const res = await apiPost('/api/order/modify-batch', {
        modifications: [{ order_id: oid, symbol: activeSymbol, new_order_type: nextType, client_id: ownerCid }],
      });
      if (res && res.orders && res.orders.length) {
        for (const o of res.orders) ordersMap.set(o.order_id, o);
        if (prevSnap) pushOrderUndo(activeSymbol, `#${oid} type → ${prevType}`, [prevSnap]);
        syncOrders();
        showToast(
          `Order #${oid} type → ${formatOrderTypeTag(nextType, sel.dataset.act)}`,
          'ok',
          null,
          prevSnap ? { label: 'Undo', onClick: undoLastOrderMove } : null,
        );
      } else {
        sel.value = prevType;
      }
    });
  });
  list.querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', async () => {
      const ownerCid = b.dataset.cidOwner !== undefined && b.dataset.cidOwner !== '' ? Number(b.dataset.cidOwner) : undefined;
      const res = await apiPost('/api/order/cancel', { order_id: Number(b.dataset.cid), client_id: ownerCid });
      if (res) showToast(`Cancelled #${b.dataset.cid}`, 'ok');
    });
  });
}

function renderOpenPositionsStrip() {
  const strip = el('openPositionsStrip');
  if (!strip) return;
  const open = [...positionsMap.values()].filter((p) => Number(p.qty || 0) !== 0);
  if (!open.length) {
    strip.classList.add('hidden');
    strip.innerHTML = '';
    return;
  }
  open.sort((a, b) => String(a.symbol).localeCompare(String(b.symbol)));
  strip.classList.remove('hidden');
  strip.innerHTML = open.map((p) => {
    const q = Number(p.qty || 0);
    const upnl = Number(p.unrealized_pnl || 0);
    return `<button type="button" class="open-pos-pill${q < 0 ? ' short' : ''}${p.symbol === activeSymbol ? ' active' : ''}" data-pos-sym="${p.symbol}" title="Switch chart to ${p.symbol}">${p.symbol} ${q > 0 ? '+' : ''}${q} ${fmtSignedUsd(upnl)}</button>`;
  }).join('');
}

function syncCustomScaleLabel() {
  const inp = el('customScalePctInput');
  const btn = el('scaleCustomBtn');
  if (!inp || !btn) return;
  const pct = Number(inp.value) || 0;
  btn.textContent = pct > 0 && pct <= 100 ? `Close ${pct}%` : 'Close %';
  const pos = positionsMap.get(activeSymbol);
  if (pos && Number(pos.qty || 0) !== 0 && pct > 0 && pct <= 100) {
    const absQ = Math.abs(Math.round(Number(pos.qty)));
    const sq = pct >= 100 ? absQ : Math.min(absQ, Math.max(1, Math.round(absQ * (pct / 100))));
    btn.title = `Close ${pct}% (${sq} of ${absQ} ${activeSymbol})`;
  } else {
    btn.title = 'Close custom % of position';
  }
}

function syncPosition() {
  const pos = positionsMap.get(activeSymbol) || { qty: 0, avg_cost: 0, unrealized_pnl: 0, realized_pnl: 0 };
  const q = quotesMap.get(activeSymbol) || {};
  const liveMark = Number(q.last || 0) || ((q.bid > 0 && q.ask > 0) ? 0.5 * (q.bid + q.ask) : 0);
  if (pos.qty !== 0 && pos.avg_cost > 0 && liveMark > 0) {
    pos.market_price = liveMark;
    pos.unrealized_pnl = (liveMark - Number(pos.avg_cost)) * Number(pos.qty) * Number(currentSpec.multiplier || 1.0);
  }
  chart.position = pos;
  const d = currentSpec.price_decimals ?? 2;
  el('posText').textContent = pos.qty === 0
    ? `FLAT 0 ${activeSymbol}`
    : `${pos.qty > 0 ? 'LONG' : 'SHORT'} ${Math.abs(pos.qty)} @ ${Number(pos.avg_cost).toFixed(d)}`;
  el('posText').style.color = pos.qty > 0 ? '#4ade80' : (pos.qty < 0 ? '#f87171' : '#e2e8f0');
  const u = Number(pos.unrealized_pnl || 0);
  const r = Number(pos.realized_pnl || 0);
  // Auto-arm Morales Max-1 Re-Entry if an open long equity closes at a Day-0 loss
  const prevPos = lastPosStateBySym.get(activeSymbol);
  if (prevPos && prevPos.qty > 0 && pos.qty === 0 && !currentSpec.is_future && r < prevPos.rpnl - 0.01) {
    if (!getReentryState(activeSymbol)) {
      const sl = getEffectiveSessionLow() || Number(prevPos.avg_cost || 0);
      setReentryState(activeSymbol, { armed: true, price: sl });
      showToast(`Stopped out on ${activeSymbol} — Max-1 Re-Entry ARMED (watch 5m MACD 620+)`, 'warn');
      renderPineOverlays(currentPinePayload);
    }
  }
  lastPosStateBySym.set(activeSymbol, { qty: Number(pos.qty || 0), rpnl: r, avg_cost: Number(pos.avg_cost || 0) });
  const uCol = u > 0.005 ? '#4ade80' : (u < -0.005 ? '#f87171' : '#e2e8f0');
  el('pnlText').innerHTML = `Open P&L: <span style="color:${uCol};font-weight:700">${fmtSignedUsd(u)}</span> | rPnL: ${fmtSignedUsd(r)}`;
  const shBanner = el('shortHoldBanner');
  if (shBanner) shBanner.classList.toggle('hidden', !(!currentSpec.is_future && Number(pos.qty || 0) < 0));
  renderOpenPositionsStrip();
  syncCustomScaleLabel();
  syncOrders();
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
    if (el('adaptiveSelect') && document.activeElement !== el('adaptiveSelect')) {
      el('adaptiveSelect').value = riskConfig.adaptive_mode || 'Off';
    }
    if (el('maxPosCapChk')) el('maxPosCapChk').checked = Boolean(riskConfig.max_pos_cap_enabled !== false);
    if (el('maxPosPctInput') && document.activeElement !== el('maxPosPctInput')) el('maxPosPctInput').value = riskConfig.max_pos_pct ?? 25;
    if (el('acctEqInput') && document.activeElement !== el('acctEqInput')) el('acctEqInput').value = riskConfig.account_equity_usd ?? 100000;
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
    stopDefaultsByMode.usd = isFut ? Math.max(3.0, (currentSpec.min_tick || 0.25) * 12) : 1.0;
    if (isFut) {
      el('offsetInput').value = String(currentSpec.min_tick);
      if (el('stopModeSelect')) {
        el('stopModeSelect').value = 'atr';
        el('stopValInput').value = String(stopDefaultsByMode.atr ?? 1.0);
      }
    } else {
      el('offsetInput').value = '0.05';
      if (el('stopModeSelect') && !userPickedEquityStopMode) {
        el('stopModeSelect').value = 'uc_low';
        el('stopValInput').value = String(stopDefaultsByMode.uc_low ?? 0.2);
      }
    }
    if (el('stopModeSelect') && el('stopModeSelect').value === 'usd') {
      el('stopValInput').value = String(stopDefaultsByMode.usd);
    }
  }
  currentMorales = payload.morales || null;
  if (el('moralesChk')) el('moralesChk').checked = showMoralesOverlay;
  if (chart && typeof chart.setOverlayFlags === 'function') {
    chart.setOverlayFlags({ moralesLevels: showMoralesOverlay && !isFut });
  }
  const adpScope = el('adaptiveScopeHint');
  if (adpScope) {
    adpScope.textContent = isFut ? 'Bypassed on Fut' : 'US SMART Eq';
    adpScope.classList.toggle('bypass', isFut);
  }
  renderAutoTrailUi();
  if (payload.indicator_config) {
    indConfig = payload.indicator_config;
    const showBa = indConfig.show_bid_ask !== false;
    const pf = getPineFlags();
    el('vwapChk').checked = Boolean(indConfig.show_vwap);
    el('lvlChk').checked = Boolean(indConfig.show_levels);
    if (el('bidAskChk')) el('bidAskChk').checked = showBa;
    if (el('indVwapChk')) el('indVwapChk').checked = Boolean(indConfig.show_vwap);
    if (el('indLvlChk')) el('indLvlChk').checked = Boolean(indConfig.show_levels);
    if (el('indBidAskChk')) el('indBidAskChk').checked = showBa;
    if (el('indOwlVolChk')) el('indOwlVolChk').checked = Boolean(indConfig.show_owl_volume);
    if (el('indHidePastLblChk')) el('indHidePastLblChk').checked = indConfig.hide_past_labels !== false;
    if (el('indPine620Chk')) el('indPine620Chk').checked = pf.morales_620;
    if (el('indPineBbChk')) el('indPineBbChk').checked = pf.bb_ss;
    if (el('indPineUcChk')) el('indPineUcChk').checked = pf.uc_ma_gap;
    if (el('indPineInfoChk')) el('indPineInfoChk').checked = pf.ticker_info;
  }
  symAvwaps = Array.isArray(payload.avwaps) ? payload.avwaps : [];
  chart.setData(payload);
  if (Array.isArray(payload.bars) && payload.bars.length) {
    renderHudOhlc(payload.bars[payload.bars.length - 1]);
  }
  currentTfAtr14 = (payload.tf_atr14 != null && Number(payload.tf_atr14) > 0)
    ? Number(payload.tf_atr14)
    : computeClientAtr14(payload.bars, 14);
  renderStopDistHint();
  renderPineOverlays(payload.pine || {});
  syncMacdUiAndChart();
  const qNow = quotesMap.get(activeSymbol);
  if (qNow) chart.updateQuoteLines(Number(qNow.bid || 0), Number(qNow.ask || 0));
  syncExtPriceLine(activeSymbol);
  renderHudLegend();
  if (indicatorsDialog && indicatorsDialog.open) renderIndicatorsDialog();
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
  renderAutoTrailUi();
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
  if (st.auto_trails) autoTrails = st.auto_trails;
  if (typeof st.session_stopouts === 'number') {
    sessionStopouts = st.session_stopouts;
    renderCanaryBanner();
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
  const cleanSym = String(sym || '').trim().toUpperCase();
  if (!cleanSym) return;
  const mySeq = ++loadSeq;
  pendingSwitchSym = cleanSym;
  renderWatchlist();
  clearPreview();
  const ovn = el('overnightChk').checked;
  const data = await apiGet(`/api/bars?symbol=${encodeURIComponent(cleanSym)}&tf=${encodeURIComponent(tf)}&use_overnight=${ovn}`);
  if (mySeq !== loadSeq) return; // Discard stale response from earlier click
  pendingSwitchSym = '';
  if (data) {
    if (data.quote) quotesMap.set(data.symbol, data.quote);
    hydrateChartPayload(data);
  } else {
    renderWatchlist();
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
            <span class="pill" style="font-size:9px;color:#7dd3fc;">${r.tf || '1D'}</span>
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
          ${ev.tf ? `<span class="pill" style="font-size:8.5px;color:#7dd3fc;">${ev.tf}</span>` : ''}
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
        syncExtPriceLine(activeSymbol);
        flashPulseDot();
      }
      renderMontageQuote();
      renderWatchlist();
    } else if (msg.type === 'chart_refresh' && msg.chart) {
      if (msg.chart.symbol === activeSymbol && msg.chart.tf === activeTf) {
        hydrateChartPayload(msg.chart);
      }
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
    } else if (msg.type === 'auto_trail_state') {
      autoTrails = msg.auto_trails || {};
      renderAutoTrailUi();
      if (msg.message) showToast(msg.message, msg.severity || 'ok');
    } else if (msg.type === 'session_stopouts') {
      sessionStopouts = Number(msg.session_stopouts || 0);
      renderCanaryBanner();
      if (sessionStopouts >= 3) showToast(`⚠ ${sessionStopouts} stop-outs today — Chop / Top Risk, slow down!`, 'err');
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
    await apiPost('/api/indicators/config', { symbol: activeSymbol, show_vwap: showV, show_levels: showL, show_bid_ask: showBa });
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
    riskConfig.default_risk_dollars = Number(btn.dataset.risk) || 250;
    syncPresetHighlight(btn.dataset.risk);
    if (preview) recalcPreview(preview);
    pushRisk();
  });
});

const pushRisk = () => apiPost('/api/risk/config', {
  sizing_mode: el('sizingModeSelect').value,
  default_risk_dollars: Number(el('riskDollarsInput').value) || 250,
  default_fixed_qty: Number(el('fixedQtyInput').value) || 100,
  default_tif: el('tifSelect').value || 'DAY',
  adaptive_mode: (el('adaptiveSelect') && el('adaptiveSelect').value) || 'Off',
  allow_outside_rth: Boolean(el('dlgAllowOutsideRthChk').checked),
  equity_overnight_routing: Boolean(el('dlgOvernightRouteChk').checked),
  split_bracket: Boolean(el('splitBracketChk').checked),
  auto_breakeven_on_tp1: Boolean(el('autoBeChk').checked),
  override_fat_finger: Boolean(el('overrideFarChk').checked),
  max_notional_usd: Number(el('maxNotionalInput').value) || 250000,
  fat_finger_equity_pct: Number(el('eqFfPctInput').value) || 5.0,
  fat_finger_ticks: Number(el('futFfTksInput').value) || 40,
  max_pos_cap_enabled: el('maxPosCapChk') ? Boolean(el('maxPosCapChk').checked) : true,
  max_pos_pct: Number((el('maxPosPctInput') && el('maxPosPctInput').value) || 25),
  account_equity_usd: Number((el('acctEqInput') && el('acctEqInput').value) || 100000),
});
[
  'sizingModeSelect', 'riskDollarsInput', 'fixedQtyInput', 'tifSelect', 'adaptiveSelect',
  'splitBracketChk', 'autoBeChk', 'overrideFarChk', 'dlgAllowOutsideRthChk',
  'dlgOvernightRouteChk', 'maxNotionalInput', 'eqFfPctInput', 'futFfTksInput',
  'maxPosCapChk', 'maxPosPctInput', 'acctEqInput',
].forEach((id) => el(id) && el(id).addEventListener('change', () => {
  if (id === 'riskDollarsInput') {
    const rv = Number(el('riskDollarsInput').value);
    if (Number.isFinite(rv) && rv > 0) riskConfig.default_risk_dollars = rv;
    syncPresetHighlight(rv);
  }
  if (preview) {
    preview.attach_bracket = el('autoBracketChk').checked;
    preview.split = el('splitBracketChk').checked;
    recalcPreview(preview);
  }
  pushRisk();
}));
el('riskDollarsInput').addEventListener('input', () => {
  el('sizingModeSelect').value = 'risk';
  const rv = Number(el('riskDollarsInput').value);
  if (Number.isFinite(rv) && rv > 0) {
    riskConfig.default_risk_dollars = rv;
  }
  syncPresetHighlight(rv);
  if (preview) recalcPreview(preview);
});
['fixedQtyInput', 'maxNotionalInput'].forEach((id) => {
  el(id).addEventListener('input', () => {
    riskConfig.max_notional_usd = Number(el('maxNotionalInput').value) || riskConfig.max_notional_usd;
    if (preview) recalcPreview(preview);
  });
});
function applyStopModeToPreview() {
  if (!preview || preview.stop_mode === 'custom') return;
  const dist = computeStopDistance(preview.entry_price);
  const { mode, val } = getStopParams();
  preview.stop_mode = mode;
  preview.stop_value = val;
  preview.stop_price = preview.action === 'BUY' ? preview.entry_price - dist : preview.entry_price + dist;
  preview.custom_tp1 = false;
  preview.custom_tp2 = false;
  recalcPreview(preview);
}
el('stopModeSelect').addEventListener('change', () => {
  const mode = el('stopModeSelect').value;
  if (!currentSpec.is_future) userPickedEquityStopMode = true;
  el('stopValInput').value = String(stopDefaultsByMode[mode] ?? 1.0);
  renderStopDistHint();
  applyStopModeToPreview();
});
el('stopValInput').addEventListener('input', () => {
  const mode = el('stopModeSelect').value;
  const v = Number(el('stopValInput').value);
  if (Number.isFinite(v) && v > 0) stopDefaultsByMode[mode] = v;
  renderStopDistHint();
  applyStopModeToPreview();
});

// DAS Execution Buttons
async function triggerDasEntry(action, mode) {
  if (el('execModeSelect').value === '2step') {
    openPreview(action, mode);
    return;
  }
  await pushRisk();
  const entry = getRefEntry(action);
  const stopDist = computeStopDistance(entry);
  const { mode: stopMode, val: stopVal } = getStopParams();
  const stopPx = action === 'BUY' ? entry - stopDist : entry + stopDist;
  let reqQty = undefined;
  let reqSplit = el('splitBracketChk').checked;
  if (el('autoBracketChk').checked && el('sizingModeSelect').value === 'risk') {
    const sz = computeDasSizing(entry, stopPx, reqSplit);
    if (sz.overBudget) {
      showToast(
        `Blocked: 1 ${activeSymbol} costs $${sz.perUnit.toFixed(2)} > $${sz.riskBudget.toFixed(0)} risk budget`,
        'err',
      );
      return;
    }
    reqQty = sz.qty;
    reqSplit = sz.effectiveSplit;
  }
  const res = await apiPost('/api/order/das-entry', {
    symbol: activeSymbol,
    action,
    entry_mode: mode,
    entry_price: (mode === 'stp' || mode === 'stp_lmt' || mode === 'lmt') ? entry : null,
    offset: Number(el('offsetInput').value) || 0,
    qty: reqQty,
    stop_price: el('autoBracketChk').checked ? stopPx : null,
    stop_mode: el('autoBracketChk').checked ? stopMode : null,
    stop_value: el('autoBracketChk').checked ? stopVal : null,
    attach_bracket: el('autoBracketChk').checked,
    split_bracket: reqSplit,
    tif: el('tifSelect').value || 'DAY',
    adaptive: (el('adaptiveSelect') && el('adaptiveSelect').value) || 'Off',
    override_fat_finger: Boolean(el('overrideFarChk').checked),
  });
  if (res) showToast(`${action} ${res.qty || ''} ${activeSymbol} sent`, 'ok');
}

el('buyAskBtn').addEventListener('click', () => {
  const ot = (el('entryOrderTypeSelect') && el('entryOrderTypeSelect').value) || 'LMT';
  triggerDasEntry('BUY', orderTypeToEntryMode(ot, 'ask_plus'));
});
el('sellBidBtn').addEventListener('click', () => {
  const ot = (el('entryOrderTypeSelect') && el('entryOrderTypeSelect').value) || 'LMT';
  triggerDasEntry('SELL', orderTypeToEntryMode(ot, 'bid_minus'));
});
if (el('entryOrderTypeSelect')) {
  el('entryOrderTypeSelect').addEventListener('change', (e) => {
    updateEntryButtonsForType();
    if (preview) {
      preview.order_type = e.target.value;
      recalcPreview(preview);
    }
  });
}
if (el('prevOrderTypeSelect')) {
  el('prevOrderTypeSelect').addEventListener('change', (e) => {
    if (!preview) return;
    preview.order_type = e.target.value;
    recalcPreview(preview);
  });
}
updateEntryButtonsForType();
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

function renderAutoTrailUi() {
  const btn = el('autoTrailBtn');
  if (!btn) return;
  const cfg = autoTrails[activeSymbol];
  if (cfg && cfg.enabled) {
    btn.textContent = `⏹ Stop Trail (${cfg.tf})`;
    btn.classList.add('btn-trail-on');
    btn.title = `Auto-Trail ACTIVE on ${activeSymbol} (${cfg.tf}, buf ${cfg.buffer} ${cfg.buffer_unit}) — ${cfg.last_status || 'running'}. Click to STOP.`;
  } else {
    btn.textContent = '🔄 Auto-Trail: OFF';
    btn.classList.remove('btn-trail-on');
    btn.title = 'Automatically ratchet protective stops on each new candle close (never widens risk)';
  }
}

async function runAction(action, extra = {}) {
  const payload = { symbol: activeSymbol, action, ...extra };
  const isStopAction = action === 'breakeven' || action === 'trail_prior_bar';
  const prevSlSnaps = isStopAction
    ? [...ordersMap.values()]
        .filter((o) => o.symbol === activeSymbol && ACTIVE_ORDER_STATUSES.includes(o.status) && String(o.role || '').startsWith('SL'))
        .map(snapshotOrderForUndo)
    : [];
  if (action === 'trail_prior_bar') {
    payload.buffer = Number(el('trailBufInput').value) || 0;
    payload.buffer_unit = el('trailBufUnit').value || '$';
  }
  const res = await apiPost('/api/order/action', payload);
  if (res) {
    if (isStopAction && prevSlSnaps.length) {
      const movedCount = Number(res.moved || 0) || (Array.isArray(res.orders) ? res.orders.length : 0);
      if (movedCount > 0) {
        const tag = action === 'breakeven' ? 'BE' : 'Trail';
        const roles = prevSlSnaps.map((s) => s.role).join('+');
        pushOrderUndo(activeSymbol, `${roles} before ${tag}`, prevSlSnaps);
        const extraTxt = (action === 'trail_prior_bar' && res.stop_price != null) ? ` → ${res.stop_price}` : '';
        showToast(`${action.toUpperCase()} ok${extraTxt}`, 'ok', null, { label: 'Undo', onClick: undoLastOrderMove });
        return;
      }
    }
    if (action.startsWith('scale_') && res.qty != null) {
      showToast(`Closed ${res.pct}% (${res.qty} ${activeSymbol}, ${res.remaining_qty} left)`, 'ok');
    } else {
      const extraTxt = (action === 'trail_prior_bar' && res.stop_price != null) ? ` → ${res.stop_price}` : '';
      showToast(`${action.toUpperCase()} ok${extraTxt}`, 'ok');
    }
    if (action === 'flatten') clearPreview();
  }
}
el('autoTrailBtn').addEventListener('click', async () => {
  const cur = autoTrails[activeSymbol];
  const turningOn = !(cur && cur.enabled);
  const res = await apiPost('/api/order/auto-trail', {
    symbol: activeSymbol,
    enabled: turningOn,
    tf: activeTf,
    buffer: Number(el('trailBufInput').value) || 0,
    buffer_unit: el('trailBufUnit').value || '$',
  });
  if (res && res.auto_trails) {
    autoTrails = res.auto_trails;
    renderAutoTrailUi();
  }
});
el('scale25Btn').addEventListener('click', () => runAction('scale_25'));
el('scale50Btn').addEventListener('click', () => runAction('scale_50'));
el('scale75Btn').addEventListener('click', () => runAction('scale_75'));
if (el('customScalePctInput')) {
  el('customScalePctInput').addEventListener('input', syncCustomScaleLabel);
}
if (el('scaleCustomBtn')) {
  el('scaleCustomBtn').addEventListener('click', () => {
    const pct = Number(el('customScalePctInput') && el('customScalePctInput').value);
    if (!Number.isFinite(pct) || pct <= 0 || pct > 100) {
      showToast('Enter a close percent between 1 and 100.', 'err');
      return;
    }
    runAction('scale_pct', { pct });
  });
}
if (el('wlBody')) {
  el('wlBody').addEventListener('click', async (e) => {
    const rmBtn = e.target.closest('button[data-rm]');
    if (rmBtn) {
      e.stopPropagation();
      const res = await apiPost('/api/watchlist/edit', { action: 'remove', name: activeWatchlist, symbol: rmBtn.dataset.rm });
      if (res) hydrateState(res);
      return;
    }
    const row = e.target.closest('.wl-row[data-sym]');
    if (row && row.dataset.sym) {
      loadSymbol(row.dataset.sym);
    }
  });
}
if (el('openPositionsStrip')) {
  el('openPositionsStrip').addEventListener('click', (e) => {
    const pill = e.target.closest('button[data-pos-sym]');
    if (pill && pill.dataset.posSym) loadSymbol(pill.dataset.posSym);
  });
}
syncCustomScaleLabel();
el('beBtn').addEventListener('click', () => runAction('breakeven'));
el('trailBarBtn').addEventListener('click', () => runAction('trail_prior_bar'));
if (el('undoOrderBtn')) el('undoOrderBtn').addEventListener('click', undoLastOrderMove);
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
  if (el('indSymTitle')) el('indSymTitle').textContent = activeSymbol;
  if (el('indScopeBadge')) {
    el('indScopeBadge').textContent = indConfig.is_custom ? 'Custom' : 'Default';
    el('indScopeBadge').className = `pill ${indConfig.is_custom ? 'ok' : ''}`;
  }
  el('avwapSymLbl').textContent = activeSymbol;
  el('indVwapChk').checked = Boolean(indConfig.show_vwap);
  el('indLvlChk').checked = Boolean(indConfig.show_levels);
  if (el('indBidAskChk')) el('indBidAskChk').checked = indConfig.show_bid_ask !== false;
  el('indOwlVolChk').checked = Boolean(indConfig.show_owl_volume);
  if (el('indHidePastLblChk')) el('indHidePastLblChk').checked = indConfig.hide_past_labels !== false;
  const pf = getPineFlags();
  if (el('indPine620Chk')) el('indPine620Chk').checked = pf.morales_620;
  if (el('indPineBbChk')) el('indPineBbChk').checked = pf.bb_ss;
  if (el('indPineUcChk')) el('indPineUcChk').checked = pf.uc_ma_gap;
  if (el('indPineInfoChk')) el('indPineInfoChk').checked = pf.ticker_info;
  syncMacdUiAndChart(false);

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
      symbol: activeSymbol,
      ma_configs: indConfig.ma_configs,
      show_vwap: el('indVwapChk').checked,
      show_levels: el('indLvlChk').checked,
      show_bid_ask: el('indBidAskChk').checked,
      show_owl_volume: el('indOwlVolChk').checked,
      hide_past_labels: el('indHidePastLblChk') ? el('indHidePastLblChk').checked : true,
      pine_indicators: {
        morales_620: Boolean(el('indPine620Chk') && el('indPine620Chk').checked),
        bb_ss: Boolean(el('indPineBbChk') && el('indPineBbChk').checked),
        uc_ma_gap: Boolean(el('indPineUcChk') && el('indPineUcChk').checked),
        ticker_info: Boolean(el('indPineInfoChk') && el('indPineInfoChk').checked),
      },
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
  const res = await apiGet(`/api/indicators/config?symbol=${encodeURIComponent(activeSymbol)}`);
  if (res) {
    if (res.config) indConfig = res.config;
    symAvwaps = Array.isArray(res.avwaps) ? res.avwaps : [];
  }
  renderIndicatorsDialog();
  indicatorsDialog.showModal();
});
['indVwapChk', 'indLvlChk', 'indBidAskChk', 'indOwlVolChk', 'indHidePastLblChk', 'indPine620Chk', 'indPineBbChk', 'indPineUcChk', 'indPineInfoChk'].forEach((id) => {
  const node = el(id);
  if (!node) return;
  node.addEventListener('change', async () => {
    const showBa = el('indBidAskChk').checked;
    if (el('bidAskChk')) el('bidAskChk').checked = showBa;
    const res = await apiPost('/api/indicators/config', {
      symbol: activeSymbol,
      show_vwap: el('indVwapChk').checked,
      show_levels: el('indLvlChk').checked,
      show_bid_ask: showBa,
      show_owl_volume: el('indOwlVolChk').checked,
      hide_past_labels: el('indHidePastLblChk') ? el('indHidePastLblChk').checked : true,
      pine_indicators: {
        morales_620: Boolean(el('indPine620Chk') && el('indPine620Chk').checked),
        bb_ss: Boolean(el('indPineBbChk') && el('indPineBbChk').checked),
        uc_ma_gap: Boolean(el('indPineUcChk') && el('indPineUcChk').checked),
        ticker_info: Boolean(el('indPineInfoChk') && el('indPineInfoChk').checked),
      },
    });
    if (res && res.chart) {
      hydrateChartPayload(res.chart);
      renderIndicatorsDialog();
    }
  });
});
if (el('moralesChk')) {
  el('moralesChk').checked = showMoralesOverlay;
  el('moralesChk').addEventListener('change', () => {
    showMoralesOverlay = Boolean(el('moralesChk').checked);
    try { localStorage.setItem('lc_show_morales', showMoralesOverlay ? '1' : '0'); } catch { /* ignore */ }
    if (chart && typeof chart.setOverlayFlags === 'function') {
      chart.setOverlayFlags({ moralesLevels: showMoralesOverlay && !currentSpec.is_future });
    }
    renderPineOverlays(currentPinePayload);
  });
}
if (el('indSaveDefaultBtn')) {
  el('indSaveDefaultBtn').addEventListener('click', async () => {
    const res = await apiPost('/api/indicators/config', { symbol: activeSymbol, apply_as_default: true });
    if (res && res.chart) {
      hydrateChartPayload(res.chart);
      renderIndicatorsDialog();
      showToast(`Saved ${activeSymbol}'s indicators as Default template`, 'ok');
    }
  });
}
if (el('indResetSymBtn')) {
  el('indResetSymBtn').addEventListener('click', async () => {
    const res = await apiPost('/api/indicators/reset', { symbol: activeSymbol });
    if (res && res.chart) {
      hydrateChartPayload(res.chart);
      renderIndicatorsDialog();
      showToast(`Reset ${activeSymbol} to Default indicator template`, 'ok');
    }
  });
}
el('maAddBtn').addEventListener('click', async () => {
  const type = el('maAddType').value;
  const period = Math.max(2, Math.min(500, Number(el('maAddPeriod').value) || 10));
  const color = el('maAddColor').value || '#f472b6';
  const next = [...(indConfig.ma_configs || []), { id: `${type}_${period}_${Date.now().toString(36).slice(-3)}`, type, period, color, enabled: true }];
  const res = await apiPost('/api/indicators/config', { symbol: activeSymbol, ma_configs: next });
  if (res && res.chart) {
    hydrateChartPayload(res.chart);
    renderIndicatorsDialog();
    showToast(`Added ${type.toUpperCase()} ${period} on ${activeSymbol}`, 'ok');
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
const ALERT_TF_CONFIGURABLE = new Set([
  'pullback_below_ma', 'reclaim_above_ma', 'pullback_below_ema', 'reclaim_above_ema',
  'pine_620_macd_bull', 'pine_620_macd_bear', 'pine_620_ema_bull', 'pine_620_ema_bear',
  'pine_bb_fire',
  'morales_uc_620_macd', 'morales_uc_620_vwap', 'morales_uc_620_stretch',
  'morales_dtss_short', 'morales_ma_res_short', 'morales_bgu_flip_short', 'morales_century_short',
]);
function defaultAlertTf(cond) {
  if (cond === 'luk_intraminute_15m_hi' || cond === 'luk_intraminute_15m_lo') return '15m';
  if (cond === 'luk_intraminute_5m_hi' || cond === 'luk_intraminute_5m_lo') return '5m';
  if (cond.startsWith('pine_620_') || cond.startsWith('morales_') || cond === 'pine_bb_fire') return '5m';
  if (cond === 'pine_bb_superstack_os' || cond === 'pine_bb_superstack_ob') return 'MTF';
  if (['cross_above_vwap', 'cross_below_vwap', 'cross_above_avwap', 'cross_below_avwap'].includes(cond)) return 'Session';
  if (['price_above', 'price_below', 'pct_move_above', 'pct_move_below'].includes(cond)) return 'Tick';
  return '1D';
}
const toggleAlertMaWrap = () => {
  const cond = el('alertCondSelect').value;
  const isCustomMa = ['pullback_below_ma', 'reclaim_above_ma', 'pullback_below_ema', 'reclaim_above_ema'].includes(cond);
  el('alertMaWrap').style.display = isCustomMa ? 'flex' : 'none';
  if (cond === 'pine_ud_ratio_above') el('alertThrInput').value = '1.2';
  else if (cond === 'pine_dist_50sma_below') el('alertThrInput').value = '1.0';
  const tfSel = el('alertTfSelect');
  if (tfSel) {
    const canPick = ALERT_TF_CONFIGURABLE.has(cond);
    tfSel.disabled = !canPick;
    tfSel.value = defaultAlertTf(cond);
    // Only allow chart bar TFs when configurable
    [...tfSel.options].forEach((opt) => {
      if (['MTF', 'Session', 'Tick'].includes(opt.value)) opt.disabled = canPick;
    });
    tfSel.title = canPick
      ? 'Select the timeframe this alert evaluates on'
      : `Fixed timeframe (${tfSel.value}) inherent to this alert condition`;
  }
};
el('alertCondSelect').addEventListener('change', toggleAlertMaWrap);
toggleAlertMaWrap();

el('alertAddBtn').addEventListener('click', async () => {
  const cond = el('alertCondSelect').value;
  const tfVal = el('alertTfSelect') ? el('alertTfSelect').value : defaultAlertTf(cond);
  const rawSel = el('alertScopeSelect').value;
  const scope = rawSel === '__ticker__'
    ? (el('alertTickerInput').value.trim().toUpperCase() || activeSymbol)
    : rawSel;
  const maType = el('alertMaTypeSelect').value;
  const maLen = Math.max(2, Math.min(500, Number(el('alertMaLenInput').value) || 21));
  const thr = Number(el('alertThrInput').value) || 0;
  const isMa = ['pullback_below_ma', 'reclaim_above_ma', 'pullback_below_ema', 'reclaim_above_ema'].includes(cond);
  const name = el('alertNameInput').value.trim() || `${scopeLabel(scope)} · [${tfVal}] ${cond}${isMa ? ` ${maType.toUpperCase()}${maLen}` : (thr ? ` ${thr}` : '')}`;
  const res = await apiPost('/api/alerts/rule', {
    name,
    scope,
    tf: tfVal,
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
  if ((e.metaKey || e.ctrlKey) && !e.shiftKey && e.key.toLowerCase() === 'z') { e.preventDefault(); undoLastOrderMove(); return; }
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

// --- Per-Ticker MACD Sub-Pane Preferences (auto-pairs 6,20,9 with 620 Setup) ---
const MACD_PREFS_KEY = 'lc_macd_prefs_v1';
let macdPrefsMap = (() => {
  try { return JSON.parse(localStorage.getItem(MACD_PREFS_KEY) || '{}') || {}; } catch { return {}; }
})();

function saveMacdPrefs() {
  try { localStorage.setItem(MACD_PREFS_KEY, JSON.stringify(macdPrefsMap)); } catch { /* ignore */ }
}

function getMacdPref(sym) {
  const cur = macdPrefsMap[sym];
  if (cur && typeof cur === 'object') {
    return {
      mode: cur.mode || 'auto',
      fast: Number(cur.fast) || 12,
      slow: Number(cur.slow) || 26,
      signal: Number(cur.signal) || 9,
    };
  }
  return { mode: 'auto', fast: 12, slow: 26, signal: 9 };
}

function resolveEffectiveMacd(sym) {
  const pref = getMacdPref(sym);
  const has620 = Boolean(getPineFlags().morales_620);
  if (pref.mode === 'off') {
    return { enabled: false, fast: pref.fast, slow: pref.slow, signal: pref.signal, tag: '' };
  }
  if (pref.mode === 'auto') {
    return has620
      ? { enabled: true, fast: 6, slow: 20, signal: 9, tag: '620' }
      : { enabled: false, fast: 12, slow: 26, signal: 9, tag: '' };
  }
  const is620 = pref.fast === 6 && pref.slow === 20 && pref.signal === 9;
  return { enabled: true, fast: pref.fast, slow: pref.slow, signal: pref.signal, tag: is620 ? '620' : '' };
}

function syncMacdUiAndChart(applyChart = true) {
  const eff = resolveEffectiveMacd(activeSymbol);
  if (el('macdChk')) el('macdChk').checked = eff.enabled;
  if (el('indMacdChk')) el('indMacdChk').checked = eff.enabled;
  if (el('indMacdFast')) el('indMacdFast').value = String(eff.fast);
  if (el('indMacdSlow')) el('indMacdSlow').value = String(eff.slow);
  if (el('indMacdSig')) el('indMacdSig').value = String(eff.signal);
  if (applyChart) chart.setMacdConfig(eff);
}

chart.attachMacdPane({
  wrap: el('macdPaneWrap'),
  container: el('macdContainer'),
  titleEl: el('macdTitle'),
  valsEl: el('macdVals'),
});

const toggleMacdEnabled = (checked) => {
  const prev = getMacdPref(activeSymbol);
  if (checked) {
    const use620Defaults = prev.mode === 'auto' && Boolean(getPineFlags().morales_620);
    macdPrefsMap[activeSymbol] = {
      mode: 'on',
      fast: use620Defaults ? 6 : prev.fast,
      slow: use620Defaults ? 20 : prev.slow,
      signal: use620Defaults ? 9 : prev.signal,
    };
  } else {
    macdPrefsMap[activeSymbol] = { ...prev, mode: 'off' };
  }
  saveMacdPrefs();
  syncMacdUiAndChart(true);
};

if (el('macdChk')) el('macdChk').addEventListener('change', (e) => toggleMacdEnabled(e.target.checked));
if (el('indMacdChk')) el('indMacdChk').addEventListener('change', (e) => toggleMacdEnabled(e.target.checked));

const applyMacdParams = (fast, slow, signal) => {
  const f = Math.max(2, Math.min(100, Math.round(Number(fast) || 12)));
  const s = Math.max(f + 1, Math.min(200, Math.round(Number(slow) || 26)));
  const g = Math.max(2, Math.min(100, Math.round(Number(signal) || 9)));
  macdPrefsMap[activeSymbol] = { mode: 'on', fast: f, slow: s, signal: g };
  saveMacdPrefs();
  syncMacdUiAndChart(true);
};
['indMacdFast', 'indMacdSlow', 'indMacdSig'].forEach((id) => {
  const node = el(id);
  if (!node) return;
  node.addEventListener('change', () => {
    applyMacdParams(el('indMacdFast').value, el('indMacdSlow').value, el('indMacdSig').value);
  });
});
if (el('macdPresetStdBtn')) el('macdPresetStdBtn').addEventListener('click', () => applyMacdParams(12, 26, 9));
if (el('macdPreset620Btn')) el('macdPreset620Btn').addEventListener('click', () => applyMacdParams(6, 20, 9));

if (el('canaryResetBtn')) {
  el('canaryResetBtn').addEventListener('click', async () => {
    const res = await apiPost('/api/session/stopouts', { action: 'reset' });
    if (res) { sessionStopouts = 0; renderCanaryBanner(); showToast('Session stop-out counter reset', 'ok'); }
  });
}

async function applyFocusDefaultAlerts() {
  const res = await apiPost('/api/alerts/apply-focus-defaults', {});
  if (!res || !res.ok) {
    showToast('Failed to auto-set Focus alerts', 'err');
    return;
  }
  alertRules = res.rules || alertRules;
  if (res.stream_plan) streamPlan = res.stream_plan;
  if (res.health) updateHealth(res.health);
  renderAlertsUi();
  updatePinBtn();
  showToast(`⚡ ${res.summary}${res.stream_added ? ' & pinned Focus to live stream' : ''}`, 'ok');
}

async function loadFocusPrepBoard(refresh = false) {
  const body = el('focusPrepBody');
  const warnBox = el('focusPrepWarnings');
  const qqqEl = el('focusPrepQqq');
  if (!body) return;
  body.innerHTML = '<div style="padding:12px;color:var(--text-muted);">Loading your Focus stocks…</div>';
  const res = await apiGet(`/api/focus-prep?refresh=${refresh ? 1 : 0}&watchlist=Focus`);
  if (!res || !res.ok) {
    body.innerHTML = '<div style="padding:12px;color:#f87171;">Failed to load Focus list.</div>';
    return;
  }
  const qr = res.qqq_regime || {};
  if (qqqEl) {
    const qMap = { PULLBACK: 'QQQ Pullback — Prime Buys', BULL: 'QQQ Uptrend', CHOP: 'QQQ Chop — Tight Stops', BEAR: 'QQQ Downtrend' };
    qqqEl.textContent = `${qMap[qr.state] || qr.label || 'QQQ'} · ${qr.exit_style || ''}`;
    qqqEl.className = `pill qqq-pill-${qr.tone || 'warn'}`;
  }
  if (warnBox) {
    const pws = res.peer_warnings || [];
    warnBox.innerHTML = pws.length
      ? pws.map((w) => `<span class="fp-warn-pill">⚠ ${w.theme}: ${w.pair.join(' & ')} move together (${w.corr}) — pick just 1 leader</span>`).join('')
      : '<span style="font-size:9.5px;color:#4ade80;">✓ No duplicate stocks moving together inside the same theme.</span>';
  }
  const plainBias = {
    LONG: 'Buy Watch',
    SHORT: 'Short Watch',
    'TWO-WAY': 'Long or Short',
    'EXTENDED / DTSS': 'Too High — Short Watch',
    WAIT: 'Wait',
  };
  const prettyLvl = (s) => String(s || '—')
    .replace('10-DMA', '1D 10 SMA')
    .replace('20-DEMA', '1D 20 EMA')
    .replace('50-DMA', '1D 50 SMA')
    .replace('6-EMA', '1D 6 EMA');
  const clusters = res.clusters || [];
  body.innerHTML = clusters.map((cl) => {
    const rows = (cl.items || []).map((it) => {
      const biasKey = String(it.bias_360 || 'WAIT').split(' ')[0];
      const lukBadges = (it.luk_lists || []).map((t) => `<span class="fp-luk-pill">${t}</span>`).join('');
      const invHtml = it.inverse_proxy
        ? `<button type="button" class="inv-proxy-btn" data-fp-sym="${it.inverse_proxy}" title="Switch chart to inverse ETF ${it.inverse_proxy}">Buy ${it.inverse_proxy}</button>`
        : '';
      const chopHtml = it.chop_uc_rate_20d == null
        ? '<span style="color:var(--text-muted)">—</span>'
        : (it.is_choppy
            ? `<div style="color:#f87171;font-weight:800" title="Whipsawed prior day low ${it.chop_uc_rate_20d.toFixed(0)}% of last 20 days">⚠ Choppy — avoid longs</div>`
            : `<div style="color:#4ade80" title="Low whipsaw (${it.chop_uc_rate_20d.toFixed(0)}% of last 20 days)">Smooth ✓</div>`);
      const distHtml = it.long_dist_pct == null
        ? ''
        : (it.within_3pct_rule
            ? `<div style="color:#4ade80">Near support ✓</div>`
            : `<div style="color:#fbbf24">Too far (+${it.long_dist_pct.toFixed(1)}%)</div>`);
      const wkHtml = it.weekly_air_gap
        ? `<div style="color:#f87171;font-weight:800">⚠ Far above weekly</div>`
        : '';
      const isBrk = String(it.short_flip || '').startsWith('<') || (it.short_flip_px != null && it.last_price != null && Number(it.short_flip_px) < Number(it.last_price) * 0.995);
      const shortPrefix = it.short_flip_px != null ? (isBrk ? 'Breaks below' : 'Resistance') : '';
      const safeLong = prettyLvl(it.long_trigger).replace(/</g, '&lt;').replace(/"/g, '&quot;');
      const safeShort = prettyLvl(it.short_flip).replace(/</g, '&lt;').replace(/"/g, '&quot;');
      const safeNotes = String(it.notes || '').replace(/"/g, '&quot;');
      return `
        <tr>
          <td style="min-width:110px;">
            <button type="button" class="btn-subtle" style="font-weight:800;padding:1px 6px;" data-fp-sym="${it.symbol}">${it.symbol}</button>
            <div style="font-size:8.8px;color:var(--text-muted);">${it.last_price != null ? '$' + Number(it.last_price).toFixed(2) : 'No daily bar'} · RS ${it.rs_rating ?? '—'}</div>
            <div style="margin-top:2px;">${lukBadges}</div>
          </td>
          <td style="min-width:115px;">
            <span class="fp-bias-${biasKey}">${plainBias[it.bias_360] || it.bias_360 || 'Wait'}</span>
            ${shortPrefix ? `<div style="font-size:8.2px;color:var(--text-muted);">${shortPrefix}</div>` : ''}
          </td>
          <td style="min-width:155px;"><input class="fp-note-inp" data-fp-field="long_trigger" data-sym="${it.symbol}" value="${safeLong}" /></td>
          <td style="min-width:165px;"><input class="fp-note-inp" data-fp-field="short_flip" data-sym="${it.symbol}" value="${safeShort}" /> ${invHtml}</td>
          <td style="font-size:9px;min-width:130px;white-space:nowrap;">${chopHtml}${distHtml}${wkHtml}</td>
          <td style="min-width:120px;"><input class="fp-note-inp" data-fp-field="notes" data-sym="${it.symbol}" placeholder="My notes…" value="${safeNotes}" /></td>
        </tr>
      `;
    }).join('');
    return `
      <div class="fp-cluster">
        <div class="fp-cluster-hdr"><span>${cl.theme}</span><span style="color:var(--text-muted);font-size:9.5px;">${cl.count} stock${cl.count === 1 ? '' : 's'}</span></div>
        <table class="fp-table">
          <thead><tr><th>Stock</th><th>Today's Plan</th><th>Buy Support (Daily)</th><th>Short Level / Inverse</th><th>Risk Warnings</th><th>My Notes</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    `;
  }).join('');

  body.querySelectorAll('button[data-fp-sym]').forEach((b) => {
    b.addEventListener('click', () => {
      if (el('focusPrepDialog') && el('focusPrepDialog').open) el('focusPrepDialog').close();
      loadSymbol(b.dataset.fpSym);
    });
  });
  body.querySelectorAll('input[data-fp-field]').forEach((inp) => {
    inp.addEventListener('change', async () => {
      const payload = { symbol: inp.dataset.sym };
      payload[inp.dataset.fpField] = inp.value;
      const saved = await apiPost('/api/focus-prep/note', payload);
      if (saved && saved.ok) showToast(`Saved ${inp.dataset.sym} ${inp.dataset.fpField.replace('_', ' ')}`, 'ok');
    });
  });
}

if (el('alertsAutoFocusBtn')) {
  el('alertsAutoFocusBtn').addEventListener('click', applyFocusDefaultAlerts);
}
if (el('focusAutoAlertsBtn')) {
  el('focusAutoAlertsBtn').addEventListener('click', applyFocusDefaultAlerts);
}

if (el('focusPrepBtn')) {
  el('focusPrepBtn').addEventListener('click', () => {
    if (el('focusPrepDialog')) el('focusPrepDialog').showModal();
    loadFocusPrepBoard(false);
  });
}
if (el('focusPrepRefreshBtn')) {
  el('focusPrepRefreshBtn').addEventListener('click', () => loadFocusPrepBoard(true));
}

window.addEventListener('resize', () => chart.resize());
connectWs();
