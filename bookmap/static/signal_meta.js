/* Single source of truth for plain-English microstructure signal labels & explanations. */

export const SIGNAL_META = {
  ABSORPTION: {
    short: 'ABS',
    title: 'Passive Absorption',
    bullLabel: 'BUY ABSORB',
    bearLabel: 'SELL ABSORB',
    neutralLabel: 'ABSORB',
    bullMeaning: 'Heavy aggressive selling hit a resting bid, but buyers absorbed it and held price up.',
    bearMeaning: 'Heavy aggressive buying hit a resting ask, but sellers absorbed it and capped price.',
    neutralMeaning: 'Heavy aggressive volume traded into a level without pushing price through.',
  },
  ICEBERG: {
    short: 'ICE',
    title: 'Hidden Iceberg (Probabilistic)',
    bullLabel: 'BUY ICEBERG',
    bearLabel: 'SELL ICEBERG',
    neutralLabel: 'ICEBERG',
    bullMeaning: 'A hidden large buyer appears to be repeatedly reloading the bid as sellers hit it.',
    bearMeaning: 'A hidden large seller appears to be repeatedly reloading the ask as buyers lift it.',
    neutralMeaning: 'Displayed size keeps reloading after fills, suggesting hidden institutional size.',
  },
  SWEEP: {
    short: 'SWP',
    title: 'Aggressive Sweep',
    bullLabel: 'BUY SWEEP',
    bearLabel: 'SELL SWEEP',
    neutralLabel: 'SWEEP',
    bullMeaning: 'Urgent buyers rapidly cleared 3+ ask price levels in under 0.3 seconds.',
    bearMeaning: 'Urgent sellers rapidly cleared 3+ bid price levels in under 0.3 seconds.',
    neutralMeaning: 'Aggressive market orders cleared 3+ consecutive price levels in under 0.3 seconds.',
  },
  WALL_PULL: {
    short: 'PUL',
    title: 'Wall Pulled (Spoof Warning)',
    bullLabel: 'ASK PULLED',
    bearLabel: 'BID PULLED',
    neutralLabel: 'WALL PULLED',
    bullMeaning: 'A large resting sell wall disappeared before getting filled — resistance just vanished.',
    bearMeaning: 'A large resting buy wall disappeared before getting filled — support just vanished.',
    neutralMeaning: 'A large resting limit order was cancelled with almost no fills (possible spoof).',
  },
  IMBALANCE: {
    short: 'IMB',
    title: 'Stacked Diagonal Imbalance',
    bullLabel: 'BUY IMBAL',
    bearLabel: 'SELL IMBAL',
    neutralLabel: 'IMBALANCE',
    bullMeaning: 'Aggressive buyers outnumbered sellers ≥3:1 across 3+ consecutive price levels.',
    bearMeaning: 'Aggressive sellers outnumbered buyers ≥3:1 across 3+ consecutive price levels.',
    neutralMeaning: 'One-sided aggressive order flow stacked across 3+ consecutive price levels.',
  },
  EXHAUSTION: {
    short: 'EXH',
    title: 'Momentum Exhaustion',
    bullLabel: 'SELL EXHAUST',
    bearLabel: 'BUY EXHAUST',
    neutralLabel: 'EXHAUSTION',
    bullMeaning: 'Sellers lost volume on a second push down and buyers stepped back in.',
    bearMeaning: 'Buyers lost volume on a second push up and sellers stepped back in.',
    neutralMeaning: 'Follow-through volume dried up on a retest, hinting at a local reversal.',
  },
  INITIATIVE_BREAKOUT: {
    short: 'BRK',
    title: 'Key-Level Breakout',
    bullLabel: 'BUY BREAKOUT',
    bearLabel: 'SELL BREAKDN',
    neutralLabel: 'BREAKOUT',
    bullMeaning: 'High-volume buying pushed decisively above a major reference level.',
    bearMeaning: 'High-volume selling pushed decisively below a major reference level.',
    neutralMeaning: 'Strong volume pushed price through a major reference level.',
  },
  TRAPPED_TRADERS: {
    short: 'TRP',
    title: 'Failed Breakout (Trap)',
    bullLabel: 'BEAR TRAP',
    bearLabel: 'BULL TRAP',
    neutralLabel: 'TRAPPED',
    bullMeaning: 'Price broke below support then snapped back inside — late sellers are trapped.',
    bearMeaning: 'Price broke above resistance then snapped back inside — late buyers are trapped.',
    neutralMeaning: 'A breakout quickly failed back inside the level, trapping breakout chasers.',
  },
  UNFINISHED_BUSINESS: {
    short: 'UFB',
    title: 'Unfinished Auction',
    bullLabel: 'UNFIN LOW',
    bearLabel: 'UNFIN HIGH',
    neutralLabel: 'UNFINISHED',
    bullMeaning: 'Session low traded both buyers and sellers — price often revisits to finish the auction.',
    bearMeaning: 'Session high traded both buyers and sellers — price often revisits to finish the auction.',
    neutralMeaning: 'Session extreme ended with two-sided volume instead of drying up cleanly.',
  },
  BLOCK_PRINT: {
    short: 'BLK',
    title: 'Large Block Trade',
    bullLabel: 'BUY BLOCK',
    bearLabel: 'SELL BLOCK',
    neutralLabel: 'BLOCK TRADE',
    bullMeaning: 'A single unusually large BUY print hit the tape (above instrument block threshold).',
    bearMeaning: 'A single unusually large SELL print hit the tape (above instrument block threshold).',
    neutralMeaning: 'A single unusually large trade printed on the tape (above block threshold).',
  },
  TAPE_SURGE: {
    short: 'SPD',
    title: 'Tape Speed Surge',
    bullLabel: 'BUY SURGE',
    bearLabel: 'SELL SURGE',
    neutralLabel: 'TAPE SURGE',
    bullMeaning: 'Trade frequency jumped sharply (≥3σ) with mostly aggressive buying hitting the ask.',
    bearMeaning: 'Trade frequency jumped sharply (≥3σ) with mostly aggressive selling hitting the bid.',
    neutralMeaning: 'Trade frequency jumped sharply (≥3σ) relative to the recent baseline.',
  },
};

export function describeEvent(ev) {
  const meta = SIGNAL_META[ev.event_type] || {
    short: 'SIG',
    title: String(ev.event_type || 'Signal').replace(/_/g, ' '),
    bullLabel: 'BUY SIGNAL',
    bearLabel: 'SELL SIGNAL',
    neutralLabel: 'SIGNAL',
    bullMeaning: 'Bullish order-flow event detected.',
    bearMeaning: 'Bearish order-flow event detected.',
    neutralMeaning: 'Order-flow event detected.',
  };
  const isBull = ev.bias === 'bull';
  const isBear = ev.bias === 'bear';
  const sideWord = isBull ? 'BUY' : (isBear ? 'SELL' : 'NEUTRAL');
  const arrow = isBull ? '▲' : (isBear ? '▼' : '●');
  const color = isBull ? '#22c55e' : (isBear ? '#ef4444' : '#94a3b8');
  const meaning = isBull ? meta.bullMeaning : (isBear ? meta.bearMeaning : meta.neutralMeaning);
  const shortLabel = isBull ? meta.bullLabel : (isBear ? meta.bearLabel : meta.neutralLabel);
  return {
    badge: `${arrow}${meta.short}`,
    sideWord,
    title: meta.title,
    meaning,
    color,
    shortLabel,
  };
}
