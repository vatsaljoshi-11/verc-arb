# VECM-ARB

**Distributed Multivariate Statistical Arbitrage Research and Execution Infrastructure**

VECM-ARB is a Python research platform for crypto statistical arbitrage built around multivariate cointegration, rolling VECM recalibration, adaptive hedge ratios, regime-aware signal generation, execution-cost simulation, and portfolio-level risk controls.

The project is intentionally not a retail trading bot. It is structured like a quant research codebase: models are reusable, assumptions are explicit, backtests include realistic frictions, diagnostics are visible, and the system is ready to evolve toward distributed research and execution services.

## System Architecture

```mermaid
flowchart TD
    A["Binance Feed<br/>REST OHLCV + WebSocket Klines"] --> B["Async Collector<br/>aiohttp + websockets"]
    B --> C["Redis Pub/Sub<br/>market event channel"]
    C --> D["Econometric Engine<br/>ADF, Johansen, Rolling VECM"]
    D --> E["Spread + Signal Engine<br/>adaptive z-score, debounce, regimes"]
    E --> F["Portfolio Optimizer<br/>market neutral, leverage, beta exposure"]
    F --> G["Execution Simulator<br/>fees, latency, slippage, impact, partial fills"]
    G --> H["Event-Driven Backtester<br/>PnL, turnover, VaR, ES"]
    H --> I["Dashboard<br/>diagnostics, risk, execution, validation"]
```

Runtime components are decoupled so the research loop can later be split into services:

```text
Market Feed -> Redis Channel -> Signal Engine -> Portfolio Engine -> Execution Simulator -> Backtester -> Dashboard
```

## Why Cointegration Instead of Correlation

Correlation measures short-horizon co-movement, typically in returns. It does not imply that price levels remain tied together. Two crypto assets can have high return correlation and still diverge structurally after a liquidity shock, listing event, leverage unwind, or regime shift.

Cointegration is the stronger condition needed for mean-reversion stat arb. If log prices `y_t` are individually non-stationary but a linear combination is stationary,

```text
s_t = beta' y_t
```

then `s_t` can be interpreted as an equilibrium deviation. The strategy trades deviations in that equilibrium relationship, not chart patterns or retail technical indicators.

## Why VECM Over Static Regression

Pair regression imposes a directional dependent variable and assumes a stable hedge ratio. Crypto baskets are multivariate, regime-dependent, and often driven by several common stochastic trends.

VECM models both the long-run equilibrium and the adjustment process:

```text
Delta y_t = alpha beta' y_{t-1} + Gamma_1 Delta y_{t-1} + ... + epsilon_t
```

- `beta` defines the cointegration vectors and spread weights.
- `alpha` defines how each asset adjusts when the spread is away from equilibrium.
- `Gamma` terms capture short-run dynamics.

VECM is therefore a better research object than a static regression when the spread is a five-asset basket such as `BTCUSDT`, `ETHUSDT`, `SOLUSDT`, `BNBUSDT`, and `XRPUSDT`.

## Realism Upgrades

The current backtest path avoids the two classic beginner mistakes: full-sample hedge-ratio lookahead and frictionless execution.

Implemented realism:

- Rolling VECM betas estimated from past windows only
- Adaptive spread construction from forward-filled rolling betas
- Johansen rank tracking and beta-stability monitoring
- Rolling ADF p-values and half-life estimates
- Volatility, trend, spread-breakdown, and cointegration-stability regime filters
- Signal debouncing, cooldowns, minimum holding periods, and volatility-scaled thresholds
- Maker/taker fee mix
- Half-spread crossing cost
- Volatility-adjusted slippage
- Latency drift cost
- Liquidity-constrained partial fills
- Square-root market impact model
- Dynamic position sizing and volatility targeting
- Leverage caps and drawdown kill-switch
- Rolling VaR and expected shortfall
- Walk-forward and parameter sensitivity validation

The default synthetic validation now produces a plausible research-scale result, not an obviously fake Sharpe:

```json
{
  "total_return": 0.0438,
  "annual_volatility": 0.1148,
  "sharpe": 2.2386,
  "sortino": 2.3375,
  "max_drawdown": -0.0300,
  "turnover": 5.0276,
  "average_gross_exposure": 0.0219
}
```

These metrics are generated from synthetic cointegrated paths and exist to validate infrastructure behavior. They are not live performance claims.

## Research Diagnostics

The platform surfaces diagnostics that a quant researcher would inspect before trusting a spread:

- ADF p-values on levels, returns, and rolling spread windows
- Johansen trace statistics and cointegration rank
- Rolling cointegration rank
- Rolling beta stability
- Spread half-life and mean-reversion speed
- Hurst exponent
- Residual autocorrelation and Ljung-Box p-values
- Z-score distribution
- Volatility regimes
- Spread breakdown states
- Execution cost decomposition
- Turnover, gross/net exposure, VaR, and expected shortfall

## Adaptive Hedge Ratios

Static hedge ratios fail when market structure changes. Crypto markets are especially prone to shifting betas because liquidity, funding, leverage, and narrative exposure can rotate quickly across assets.

VECM-ARB includes:

- Rolling OLS hedge ratios as a regression baseline
- Kalman-filter dynamic pair hedge ratios
- Rolling Johansen/VECM beta recalibration for multivariate spreads
- Dashboard visualization of beta and hedge-ratio evolution

## Execution Model

The execution simulator is conservative by design. A rebalance can be partially filled if requested notional exceeds liquidity capacity. Costs include:

```text
total_cost =
    maker_fees
  + taker_fees
  + half_spread_cost
  + volatility_adjusted_slippage
  + latency_cost
  + square_root_market_impact
```

The square-root impact assumption follows common institutional execution research: impact grows sublinearly with participation rate but increases with realized volatility and trade size. This makes turnover a first-class research variable.

## Repository Layout

```text
vecm-arb/
├── configs/
├── data/
├── examples/
├── notebooks/
├── src/
│   ├── ingestion/
│   ├── preprocessing/
│   ├── econometrics/
│   ├── spreads/
│   ├── signals/
│   ├── optimization/
│   ├── execution/
│   ├── backtesting/
│   ├── distributed/
│   ├── visualization/
│   ├── dashboard/
│   ├── research/
│   └── utils/
├── tests/
├── main.py
├── requirements.txt
└── README.md
```

## Setup

```bash
cd vecm-arb
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run the Research Pipeline

```bash
.venv/bin/python main.py backtest --n-bars 1500 --z-window 96 --entry-z 2.25
```

Outputs are written to `data/processed/demo_backtest/`:

- `metrics.json`
- `equity.csv`
- `signals.csv`
- `target_weights.csv`
- `trades.csv`
- `execution.csv`
- `risk.csv`
- `rolling_johansen.csv`
- `rolling_adf_pvalue.csv`
- `rolling_half_life.csv`
- `walk_forward.csv`
- `parameter_sensitivity.csv`

## Launch Dashboard

```bash
.venv/bin/python -m streamlit run src/dashboard/app.py --server.port 8501
```

Dashboard sections:

- Strategy Monitor
- Regime State
- Research Diagnostics
- Cointegration Health
- Adaptive Hedge Ratios
- Risk Monitor
- Execution Metrics
- Architecture

The dashboard uses explicit error boundaries around charts and tables so parameter failures do not expose raw tracebacks to users.

## Download Binance Historical Data

```bash
.venv/bin/python main.py download \
  --symbols BTCUSDT ETHUSDT SOLUSDT BNBUSDT XRPUSDT \
  --start 2022-01-01 \
  --interval 1h
```

## Tests

```bash
.venv/bin/python -m pytest -q
```

Current tests cover preprocessing, Johansen/VECM dimensions, the end-to-end research pipeline, signal debouncing, and execution partial fills.

## Limitations

This is still research infrastructure, not a production trading system. Missing pieces before any real deployment:

- Exchange-specific order-book replay
- Queue-position modeling from L2/L3 data
- Funding, borrow, liquidation, and margin constraints
- Robust symbol universe selection and delisting handling
- Purged and embargoed cross-validation for live research
- Persistent feature store and model registry
- CI/CD with regression backtest gates
- Live order management system and kill-switch governance
- Formal monitoring with Prometheus/Grafana or equivalent

## Future Work

- Replace synthetic validation with walk-forward Binance historical studies
- Add funding-rate and open-interest features for perpetual futures
- Integrate Kafka/Redpanda for durable event streams
- Add online state-space VECM updates
- Extend Kalman filtering to multivariate dynamic beta estimation
- Add constrained execution scheduling and child-order simulation
- Add portfolio attribution by spread, asset, and execution cost bucket

