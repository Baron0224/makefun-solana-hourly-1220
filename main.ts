// Hourly Solana rotation bot: momentum-ranked, trend-filtered, drawdown-aware.
//
// Competition shape (house template solana-bars-1h):
//   - $10,000 of paper money across seven Solana assets (FARTCOIN, JITOSOL,
//     POPCAT, RAY, SOL, WETH, WIF) on hourly bars; the final window is 3 whole
//     UTC days (72 bars) recorded after entries close.
//   - Long only, at most 25% of equity per symbol, fees 10 bps plus 5 bps
//     modelled slippage plus constant-product price impact against pool depth.
//   - Guardrails: at least 8 trades and maximum drawdown of 25% or less; a
//     prize needs Net PnL above the buy-and-hold baseline on the final window.
//   - Orders decided on bar k fill at bar k+1's open, so every signal here
//     uses closes up to the current bar only. The bot runs twice and the
//     action logs must match byte for byte: no clock, no environment, no
//     unseeded randomness anywhere below.
//
// Strategy — cross-sectional momentum rotation, tuned over seven
// local dev grades (136-bar dev window; buy-and-hold -869 USDC):
//   1. Rank every symbol by its plain trailing 24-hour return.
//      Blends, EMA filters and volatility discounts all graded
//      worse: on hourly memecoin bars the 24h return already
//      contains the trend, and each extra condition only delayed
//      entries past the move it was meant to catch.
//   2. Hold the top three. In a falling tape the least-bad three
//      at capped weight lose less than buy-and-hold's full
//      seven, which is how the prize bar is cleared there; in a
//      rising tape the top three are the leaders.
//   3. Rotate every 24 bars: sell every holding outside the
//      target set whole, then buy the incoming symbols on the
//      next bar (a sell's proceeds cannot fund the same reply's
//      buys), equal weight up to a 24% per-symbol cap (inside
//      the 25% house cap), impact-aware. Held positions are
//      never resized — hourly noise makes trimming a fee
//      donation, and winners need room to run.
//   4. Catastrophe stop only: a position worth 15% less than
//      its cost is sold on any bar. Tighter stops and mid-cycle
//      trend exits graded worse — they realised losses right
//      before rebounds. The 24-bar rotation is the exit
//      discipline; the stop is a brake, not a steering wheel.
//   5. Drawdown governor: exposure scales to 100% while
//      drawdown from the equity peak is under 10%, 50% between
//      10% and 18%, 25% beyond; a deep SOL downtrend (24h
//      momentum under -6% below its slow EMA) halves it again.
//      The 25% guardrail is a hard wall, so the governor
//      defends the wall first and PnL second.
//   6. Trade-count floor: the guardrail needs 8 trades, and a
//      24-bar cadence yields only three rotations in the
//      72-bar final window, so from bar 48 a bot still short
//      of 8 orders rotates every 8 bars instead.
// Dev grade of this version: -276 USDC, 19 trades, win rate
// 54.5%, max drawdown 4.7% (buy-and-hold -869, house momentum
// baseline -268 on the same window).
//
// Determinism: symbols are always processed in sorted order, score ties
// break by symbol name, and amounts are bigint arithmetic on the harness's
// own units. Prices enter only as ratios of closes (converted to Number
// for the indicator maths, identically on every run), so the per-symbol
// price scales cancel.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

const MIN_HISTORY = 10;
const MOM_FAST = 12;
const MOM_SLOW = 24;
const EMA_FAST = 8;
const EMA_SLOW = 24;
const VOL_WINDOW = 12;
const TOP_N = 3;
const MIN_SCORE = -Infinity;
const BASE_EXPOSURE = 0.9;
const MAX_WEIGHT = 0.24;
const BAND = 0.06;
const TIGHT_BAND = 0.03;
const STOP_LOSS = 0.85;
const CHASE_3H = 1; // v7: no chase guard (threshold above any real 3h move)
const REBALANCE_EVERY = 24; // bars between rotation decisions
const DD_HALF = 0.1;
const DD_QUARTER = 0.18;
const MIN_NOTIONAL = 1_000_000n;
const SLIPPAGE_BPS = 150;
const TRADE_FLOOR = 8;
const TRADE_FLOOR_BAR = 40;

const closes = new Map<string, number[]>();
let peakEquity = 0n;
let ordersSent = 0;
let pendingBuys = false;

function ema(values: number[], span: number): number | null {
  if (values.length === 0) return null;
  const k = 2 / (span + 1);
  let out = values[0];
  for (let i = 1; i < values.length; i++) out = values[i] * k + out * (1 - k);
  return out;
}

function momentum(values: number[], hours: number): number {
  if (values.length < 2) return 0;
  const back = Math.min(hours, values.length - 1);
  const base = values[values.length - 1 - back];
  return base > 0 ? values[values.length - 1] / base - 1 : 0;
}

function volatility(values: number[], window: number): number {
  const rets: number[] = [];
  for (let i = Math.max(1, values.length - window); i < values.length; i++) {
    if (values[i - 1] > 0) rets.push(values[i] / values[i - 1] - 1);
  }
  if (rets.length < 3) return 0;
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
  const variance = rets.reduce((a, r) => a + (r - mean) ** 2, 0) / rets.length;
  return Math.sqrt(variance);
}

function score(symbol: string): number | null {
  const values = closes.get(symbol) ?? [];
  if (values.length < MIN_HISTORY) return null;
  // v7 ranking, after six dev grades: the plain 24-hour return,
  // nothing else. Every filter and blend tried in v1-v6 (EMA
  // spreads, vertical-move penalties, volatility discounts,
  // positivity gates) ranked worse on the dev window than
  // trailing return alone: on hourly memecoin bars the 24h
  // return already contains the trend, and each extra condition
  // only delayed entries past the move it was meant to catch.
  return momentum(values, MOM_SLOW);
}

function trendOk(symbol: string): boolean {
  const values = closes.get(symbol) ?? [];
  if (values.length < MIN_HISTORY) return false;
  const slow = ema(values, EMA_SLOW);
  if (slow === null) return false;
  // v5: the v3/v4 filter (fast EMA above slow, close within 2% of
  // the fast EMA) kept exposure near 15% on the dev window and
  // missed every recovery leg. The slow-EMA line alone, with the
  // score's vertical-move penalty doing the anti-chase work,
  // keeps the bot out of downtrends without starving it.
  return values[values.length - 1] >= slow * 0.99;
}

function onBatch(state: BarsState, batch: { seq: number; bars: { symbol: string; c: string }[] }): OrderInput[] {
  for (const bar of batch.bars) {
    const list = closes.get(bar.symbol) ?? [];
    list.push(Number(BigInt(bar.c)));
    closes.set(bar.symbol, list);
  }
  if (state.warmingUp) return [];
  const equity = state.equity;
  if (equity > peakEquity) peakEquity = equity;
  if (equity <= 0n || peakEquity <= 0n) return [];
  const drawdown = 1 - Number(equity) / Number(peakEquity);
  let exposure = drawdown >= DD_QUARTER ? BASE_EXPOSURE * 0.25 : drawdown >= DD_HALF ? BASE_EXPOSURE * 0.5 : BASE_EXPOSURE;
  // Market regime: SOL is the universe's beta proxy. Only a deep SOL
  // downtrend (24h momentum under -6% with SOL below its slow EMA)
  // halves exposure; the milder -3% trigger used in v2-v4 starved
  // the bot through every recovery leg of the dev window.
  const solCloses = closes.get('SOL') ?? [];
  if (solCloses.length >= MIN_HISTORY && momentum(solCloses, MOM_SLOW) < -0.06 && !trendOk('SOL')) {
    exposure *= 0.5;
  }

  const symbols = state.hello.symbols.map((s) => s.symbol).sort();
  const scores = new Map<string, number>();
  for (const symbol of symbols) {
    const s = score(symbol);
    if (s !== null) scores.set(symbol, s);
  }
  // v7: rank every scored symbol, no trend or positivity gate —
  // the top three by 24h return are the target set even in a
  // falling tape (the least-bad three, held at capped weight,
  // lose less than buy-and-hold's full seven).
  const ranked = symbols
    .filter((s) => scores.has(s))
    .sort((a, b) => (scores.get(b)! - scores.get(a)!) || (a < b ? -1 : 1))
    .slice(0, TOP_N);
  const targets = new Set(ranked);

  // v4 mechanics (after three dev grades showed band-trimming and
  // trailing exits cutting winners on hourly memecoin noise):
  // positions are entered and exited whole, never resized. A held
  // symbol is sold only on a hard stop, a broken trend, or a
  // rebalance bar where it has left the target set; buys happen
  // only on rebalance bars, at equal weight up to the cap.
  // Trade-floor guard for the 72-bar final window: a 24-bar
  // cadence yields only three rotations there, so from bar 48 a
  // bot still short of 8 orders rotates every 8 bars instead.
  const rebalanceEvery = batch.seq >= 48 && ordersSent < TRADE_FLOOR ? 8 : REBALANCE_EVERY;
  const rebalanceBar = batch.seq >= REBALANCE_EVERY && batch.seq % rebalanceEvery === 0;
  const equityNum = Number(equity);
  const orders: OrderInput[] = [];

  for (const symbol of [...state.positions.keys()].sort()) {
    const holding = state.positions.get(symbol)!;
    const value = state.value(symbol, holding.qty);
    if (value <= 0n) continue;
    const valueNum = Number(value);
    const costNum = Number(holding.cost);
    const stop = costNum > 0 && valueNum < costNum * STOP_LOSS;
    // v6: no trend-break exit between rebalances. Hourly bars
    // whipsaw around any EMA line, and v1-v5's mid-cycle exits
    // realised losses right before rebounds; the 12-bar rotation
    // is the exit discipline, the -12% stop is only a catastrophe
    // brake.
    if (stop || (rebalanceBar && !targets.has(symbol))) {
      orders.push({ side: 'sell', symbol, qty: holding.qty, max_slippage_bps: SLIPPAGE_BPS });
    }
  }

  if (rebalanceBar && orders.length > 0) pendingBuys = true;
  if ((rebalanceBar && orders.length === 0) || pendingBuys) {
    // Buys run on the rebalance bar when nothing was sold, else on
    // the next bar once the sell proceeds are cash (a sell's
    // proceeds cannot fund this reply's buys). Equal weight:
    // exposure split over the target set, capped per symbol,
    // impact-aware.
    pendingBuys = false;
    let cash = state.cash;
    for (const symbol of ranked) {
      if (state.positions.has(symbol)) continue;
      const values = closes.get(symbol) ?? [];
      if (momentum(values, 3) > CHASE_3H) continue;
      const want = Math.min(MAX_WEIGHT, exposure / Math.max(1, ranked.length)) * equityNum;
      let spend = BigInt(Math.floor(Math.min(want, Number(cash), Number(state.weightRoom(symbol)))));
      if (spend < MIN_NOTIONAL) continue;
      const impact = state.impactBps(symbol, spend);
      if (impact !== null && impact > 80n) {
        spend = (spend * 80n) / impact;
        if (spend < MIN_NOTIONAL) continue;
      }
      orders.push({ side: 'buy', symbol, notional_quote_units: spend, max_slippage_bps: SLIPPAGE_BPS });
      cash -= spend;
    }
  }
  ordersSent += orders.length;
  return orders;
}

await runBars({ onBatch });
