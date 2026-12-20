/* Synchronized CVD (Cumulative Volume Delta) + Cont-Kukanov-Stoikov OFI oscillator panel. */

export class FlowOscillatorPanel {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d', { alpha: false });
    this.cvdSeries = [];
    this.ofiSeries = [];
    this.speedSeries = [];
    this.lastTape = { prints_per_sec: 0, vol_per_sec: 0, speed_z: 0 };
    this.maxPoints = 300;
    this.width = 900;
    this.height = 110;
    this.dpr = window.devicePixelRatio || 1;
    this.resize();
  }

  resize() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = Math.max(200, Math.floor(rect.width));
    this.height = Math.max(70, Math.floor(rect.height));
    this.canvas.width = Math.floor(this.width * this.dpr);
    this.canvas.height = Math.floor(this.height * this.dpr);
    this.canvas.style.width = `${this.width}px`;
    this.canvas.style.height = `${this.height}px`;
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
  }

  reset() {
    this.cvdSeries = [];
    this.ofiSeries = [];
    this.speedSeries = [];
    this.lastTape = { prints_per_sec: 0, vol_per_sec: 0, speed_z: 0 };
  }

  push(cvd, ofiZ, tape) {
    this.cvdSeries.push(Number(cvd) || 0);
    this.ofiSeries.push(Number(ofiZ) || 0);
    if (tape) this.lastTape = tape;
    const pps = Number((tape && tape.prints_per_sec) || 0);
    this.speedSeries.push(pps);
    if (this.cvdSeries.length > this.maxPoints) this.cvdSeries.shift();
    if (this.ofiSeries.length > this.maxPoints) this.ofiSeries.shift();
    if (this.speedSeries.length > this.maxPoints) this.speedSeries.shift();
  }

  render() {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    ctx.fillStyle = '#090e19';
    ctx.fillRect(0, 0, w, h);

    // Midline for OFI z-score
    const midY = h * 0.5;
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.2)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.stroke();

    const n = this.cvdSeries.length;
    if (n < 2) return;
    const dx = w / Math.max(1, this.maxPoints - 1);
    const startX = w - (n - 1) * dx;

    // 1. OFI z-score histogram bars
    const barW = Math.max(1.5, dx * 0.7);
    for (let i = 0; i < n; i++) {
      const z = Math.max(-3.5, Math.min(3.5, this.ofiSeries[i]));
      const bh = (z / 3.5) * (h * 0.42);
      const x = startX + i * dx;
      ctx.fillStyle = z >= 0 ? 'rgba(34, 211, 238, 0.45)' : 'rgba(251, 146, 60, 0.45)';
      ctx.fillRect(x - barW * 0.5, z >= 0 ? midY - bh : midY, barW, Math.abs(bh));
    }

    // 2. Tape Speed velocity curve (subtle amber line)
    let maxS = 1;
    for (const v of this.speedSeries) if (v > maxS) maxS = v;
    if (maxS > 0 && this.speedSeries.length >= 2) {
      ctx.strokeStyle = 'rgba(250, 204, 21, 0.45)';
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      for (let i = 0; i < this.speedSeries.length; i++) {
        const x = startX + i * dx;
        const y = h - 6 - (this.speedSeries[i] / maxS) * (h * 0.35);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // 3. CVD curve
    let minC = Infinity;
    let maxC = -Infinity;
    for (const v of this.cvdSeries) {
      if (v < minC) minC = v;
      if (v > maxC) maxC = v;
    }
    const span = Math.max(1, maxC - minC);
    ctx.strokeStyle = '#a78bfa';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = startX + i * dx;
      const y = h - 10 - ((this.cvdSeries[i] - minC) / span) * (h - 20);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Labels
    const lastCvd = this.cvdSeries[n - 1];
    const lastOfi = this.ofiSeries[n - 1];
    ctx.font = '700 10px ui-monospace, SFMono-Regular, monospace';
    ctx.fillStyle = '#c4b5fd';
    ctx.fillText(`CVD: ${lastCvd >= 0 ? '+' : ''}${Math.round(lastCvd)}`, 8, 14);
    ctx.fillStyle = lastOfi >= 0 ? '#67e8f9' : '#fdba74';
    ctx.fillText(`OFI z: ${lastOfi >= 0 ? '+' : ''}${lastOfi.toFixed(2)}`, 125, 14);
    const tp = this.lastTape || { prints_per_sec: 0, vol_per_sec: 0, speed_z: 0 };
    ctx.fillStyle = tp.speed_z >= 2.5 ? '#fde047' : '#94a3b8';
    ctx.fillText(
      `Tape: ${Number(tp.prints_per_sec || 0).toFixed(0)}p/s · ${Math.round(tp.vol_per_sec || 0)}v/s (${tp.speed_z >= 0 ? '+' : ''}${Number(tp.speed_z || 0).toFixed(1)}σ)`,
      245,
      14,
    );
  }
}
