/* Off-main-thread Bookmap heatmap normalization Web Worker.
 * Implements multi-scale log-ratio normalization tuned for authentic Bookmap contrast:
 *   - Average resting levels stay calm deep-navy / steel-blue
 *   - Genuine institutional walls pop unmistakably in orange / amber / gold / white
 *   - O(n) prefix sums of log(1 + size) for tight (±30) & wide (±200) local windows
 *   - Temporal exponential smoothing per absolute price tick bucket
 *   - Sliding 60-column percentile cutoffs (p20 / p98.5) + steeper perceptual gamma
 *   - Emits [price, r, g, b, intensity, size] so the crosshair HUD displays exact size
 */

const LUTCACHE = {};

function makeLut(stops) {
  const lut = new Uint8ClampedArray(256 * 4);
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
    lut[i * 4 + 0] = Math.round(s0[1] + (s1[1] - s0[1]) * f);
    lut[i * 4 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * f);
    lut[i * 4 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * f);
    lut[i * 4 + 3] = Math.round(s0[4] + (s1[4] - s0[4]) * f);
  }
  return lut;
}

// Authentic Bookmap Classic: deep navy -> steel blue -> muted cyan -> glowing orange -> gold -> white
LUTCACHE.classic = makeLut([
  [0.00, 6, 9, 18, 255],
  [0.14, 14, 28, 56, 255],
  [0.38, 28, 62, 114, 255],
  [0.62, 62, 110, 152, 255],
  [0.77, 198, 92, 24, 255],
  [0.88, 245, 166, 35, 255],
  [0.95, 255, 224, 88, 255],
  [1.00, 255, 252, 232, 255],
]);

// Bookmap Grayscale monochrome
LUTCACHE.grayscale = makeLut([
  [0.00, 8, 10, 14, 255],
  [0.30, 26, 32, 42, 255],
  [0.58, 68, 78, 92, 255],
  [0.80, 148, 158, 170, 255],
  [0.94, 220, 226, 234, 255],
  [1.00, 255, 255, 255, 255],
]);

LUTCACHE.inferno = makeLut([
  [0.00, 7, 10, 18, 255],
  [0.25, 21, 30, 68, 255],
  [0.50, 43, 86, 152, 255],
  [0.70, 15, 168, 178, 255],
  [0.84, 244, 198, 52, 255],
  [0.94, 246, 118, 36, 255],
  [1.00, 255, 252, 232, 255],
]);

LUTCACHE.iceberg = makeLut([
  [0.00, 6, 12, 20, 255],
  [0.30, 12, 40, 68, 255],
  [0.58, 18, 102, 142, 255],
  [0.80, 56, 206, 222, 255],
  [0.93, 180, 248, 255, 255],
  [1.00, 255, 255, 255, 255],
]);

LUTCACHE.viridis = makeLut([
  [0.00, 8, 10, 20, 255],
  [0.28, 52, 28, 86, 255],
  [0.52, 38, 98, 132, 255],
  [0.74, 48, 172, 118, 255],
  [0.90, 186, 220, 52, 255],
  [1.00, 253, 231, 37, 255],
]);

let rollingSamples = [];
const MAX_ROLL_COLS = 60;
const smoothBg = new Map();

function percentile(sorted, p) {
  if (!sorted.length) return 0;
  const idx = Math.max(0, Math.min(sorted.length - 1, Math.floor(p * (sorted.length - 1))));
  return sorted[idx];
}

function normalizeColumn(levels, minTick, contrastGain, scheme) {
  const safeScheme = LUTCACHE[scheme] ? scheme : 'classic';
  if (!levels || !levels.length) {
    return {
      prices: new Float64Array(0),
      lutIdx: new Uint8Array(0),
      sizes: new Float32Array(0),
      scheme: safeScheme,
      lo: 0,
      hi: 1,
    };
  }

  const items = levels
    .map(([price, size]) => ({
      tk: Math.round(price / minTick),
      price,
      size: Math.max(0, size),
      logSz: Math.log1p(Math.max(0, size)),
    }))
    .filter((d) => d.size > 0)
    .sort((a, b) => a.tk - b.tk);

  const n = items.length;
  if (n === 0) {
    return {
      prices: new Float64Array(0),
      lutIdx: new Uint8Array(0),
      sizes: new Float32Array(0),
      scheme: safeScheme,
      lo: 0,
      hi: 1,
    };
  }

  const pref = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + items[i].logSz;

  const colRatios = new Float32Array(n);
  let leftTight = 0;
  let rightTight = 0;
  let leftWide = 0;
  let rightWide = 0;

  for (let i = 0; i < n; i++) {
    const tk = items[i].tk;
    while (leftTight < n && items[leftTight].tk < tk - 30) leftTight++;
    while (rightTight < n && items[rightTight].tk <= tk + 30) rightTight++;
    while (leftWide < n && items[leftWide].tk < tk - 200) leftWide++;
    while (rightWide < n && items[rightWide].tk <= tk + 200) rightWide++;

    const tightCnt = Math.max(1, rightTight - leftTight);
    const wideCnt = Math.max(1, rightWide - leftWide);
    const tightMean = (pref[rightTight] - pref[leftTight]) / tightCnt;
    const wideMean = (pref[rightWide] - pref[leftWide]) / wideCnt;
    const rawBg = 0.65 * tightMean + 0.35 * wideMean;

    const prevBg = smoothBg.get(tk);
    const bg = prevBg === undefined ? rawBg : 0.88 * prevBg + 0.12 * rawBg;
    smoothBg.set(tk, bg);

    // Stronger background subtraction so noise stays deep navy while walls stand out cleanly
    colRatios[i] = items[i].logSz - bg * 0.78;
  }

  if (smoothBg.size > 4000) {
    let del = smoothBg.size - 3000;
    for (const k of smoothBg.keys()) {
      smoothBg.delete(k);
      if (--del <= 0) break;
    }
  }

  const colSample = new Array(n);
  for (let i = 0; i < n; i++) colSample[i] = colRatios[i];
  rollingSamples.push(colSample);
  if (rollingSamples.length > MAX_ROLL_COLS) rollingSamples.shift();

  const merged = [];
  for (let c = 0; c < rollingSamples.length; c++) {
    const arr = rollingSamples[c];
    for (let j = 0; j < arr.length; j++) merged.push(arr[j]);
  }
  merged.sort((a, b) => a - b);
  const lowCut = percentile(merged, 0.20);
  const highCut = Math.max(lowCut + 0.55, percentile(merged, 0.985));
  const invSpan = 1.0 / (highCut - lowCut);
  const gain = Math.max(0.5, Math.min(2.6, Number(contrastGain) || 1.0));
  const gamma = 1.85 / gain;

  const prices = new Float64Array(n);
  const lutIdx = new Uint8Array(n);
  const sizes = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let v = (colRatios[i] - lowCut) * invSpan;
    v = Math.max(0, Math.min(1, v));
    v = Math.pow(v, gamma);
    prices[i] = items[i].price;
    lutIdx[i] = Math.max(0, Math.min(255, Math.round(v * 255)));
    sizes[i] = items[i].size;
  }
  return { prices, lutIdx, sizes, scheme: safeScheme, lo: lowCut, hi: highCut };
}

self.onmessage = (ev) => {
  const msg = ev.data;
  if (!msg) return;
  if (msg.type === 'reset') {
    rollingSamples = [];
    smoothBg.clear();
    return;
  }
  if (msg.type === 'batch') {
    const transfer = [];
    const results = msg.columns.map((col) => {
      const merged = [...(col.bids || []), ...(col.asks || [])];
      const norm = normalizeColumn(merged, msg.minTick, msg.contrast, msg.scheme);
      transfer.push(norm.prices.buffer, norm.lutIdx.buffer, norm.sizes.buffer);
      return {
        ts_ns: col.ts_ns,
        bbo_bid: col.bbo_bid,
        bbo_ask: col.bbo_ask,
        prices: norm.prices,
        lutIdx: norm.lutIdx,
        sizes: norm.sizes,
        scheme: norm.scheme,
      };
    });
    self.postMessage({ type: 'batch_result', id: msg.id, columns: results }, transfer);
  } else if (msg.type === 'column') {
    const merged = [...(msg.bids || []), ...(msg.asks || [])];
    const norm = normalizeColumn(merged, msg.minTick, msg.contrast, msg.scheme);
    const transfer = [norm.prices.buffer, norm.lutIdx.buffer, norm.sizes.buffer];
    self.postMessage(
      {
        type: 'column_result',
        ts_ns: msg.ts_ns,
        bbo_bid: msg.bbo_bid,
        bbo_ask: msg.bbo_ask,
        prices: norm.prices,
        lutIdx: norm.lutIdx,
        sizes: norm.sizes,
        scheme: norm.scheme,
      },
      transfer,
    );
  }
};
