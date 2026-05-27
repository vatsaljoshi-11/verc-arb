from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.research.pipeline import ResearchArtifacts, run_offline_vecm_research
from src.visualization.plots import ResearchPlotter


LOGGER = logging.getLogger("vecm_arb.dashboard")

st.set_page_config(page_title="VECM-ARB", page_icon=None, layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: #080c12; color: #d7dee9; }
    [data-testid="stSidebar"] { background: #0d141d; border-right: 1px solid rgba(148,163,184,0.12); }
    .block-container { padding: 1.2rem 2.2rem 2.4rem; max-width: 1680px; }
    h1 { font-size: 1.55rem; font-weight: 650; margin-bottom: 0.15rem; }
    h2, h3 { font-weight: 620; letter-spacing: 0; }
    div[data-testid="stMetric"] {
        background: #0f1720; border: 1px solid rgba(148,163,184,0.16);
        padding: 0.85rem 0.95rem; border-radius: 8px;
    }
    [data-testid="stMetricLabel"] { color: #93a4b8; }
    [data-testid="stMetricValue"] { color: #edf4ff; font-size: 1.35rem; }
    .section-title { color: #e6edf3; font-size: 1.02rem; font-weight: 650; margin: 1.0rem 0 0.5rem; }
    .subtle { color: #8da2b7; font-size: 0.88rem; }
    .status-ok, .status-warn, .status-bad {
        display: inline-block; padding: 0.35rem 0.65rem; border-radius: 999px;
        font-size: 0.78rem; font-weight: 700; letter-spacing: 0.03em;
    }
    .status-ok { color: #bbf7d0; background: rgba(34,197,94,0.12); border: 1px solid rgba(34,197,94,0.35); }
    .status-warn { color: #fde68a; background: rgba(245,158,11,0.12); border: 1px solid rgba(245,158,11,0.35); }
    .status-bad { color: #fecaca; background: rgba(239,68,68,0.12); border: 1px solid rgba(239,68,68,0.35); }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_artifacts(n_bars: int, seed: int, z_window: int, entry_z: float, include_validation: bool) -> ResearchArtifacts:
    return run_offline_vecm_research(
        n_bars=n_bars,
        seed=seed,
        rolling_window=z_window,
        entry_z=entry_z,
        include_validation=include_validation,
    )


def safe_plotly(fig_factory, *args, **kwargs) -> None:
    try:
        fig = fig_factory(*args, **kwargs)
        if isinstance(fig, go.Figure):
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Chart is unavailable for the current sample.")
    except Exception as exc:
        LOGGER.exception("Chart rendering failed: %s", exc)
        st.warning("This chart could not be rendered for the current parameter set.")


def safe_dataframe(frame: pd.DataFrame | pd.Series, **kwargs) -> None:
    try:
        if isinstance(frame, pd.Series):
            frame = frame.to_frame()
        clean = frame.replace([np.inf, -np.inf], np.nan).copy()
        for column in clean.columns:
            if clean[column].dtype == "object":
                clean[column] = clean[column].map(lambda value: "" if pd.isna(value) else str(value))
        st.dataframe(clean, width="stretch", **kwargs)
    except Exception as exc:
        LOGGER.exception("Dataframe rendering failed: %s", exc)
        st.warning("This table is unavailable for the current parameter set.")


def metric_value(value: float, fmt: str = "{:.2f}") -> str:
    if value is None or not np.isfinite(value):
        return "n/a"
    return fmt.format(value)


def status_class(status: str) -> str:
    if status == "TRADING ENABLED":
        return "status-ok"
    if status in {"HIGH VOLATILITY REGIME", "TREND DISLOCATION"}:
        return "status-warn"
    return "status-bad"


with st.sidebar:
    st.title("VECM-ARB")
    st.caption("Institutional research cockpit")
    n_bars = st.slider("Bars", min_value=800, max_value=3000, value=1500, step=100)
    z_window = st.slider("Z-score window", min_value=48, max_value=240, value=96, step=12)
    entry_z = st.slider("Entry z", min_value=1.75, max_value=3.50, value=2.25, step=0.05)
    seed = st.number_input("Synthetic seed", min_value=1, max_value=9999, value=42)
    include_validation = st.checkbox("Run validation", value=True)

try:
    with st.spinner("Running VECM research stack..."):
        artifacts = load_artifacts(n_bars, seed, z_window, entry_z, include_validation)
except Exception as exc:
    LOGGER.exception("Research pipeline failed: %s", exc)
    st.error("The research pipeline could not complete for this parameter set. Try a longer sample or wider z-score window.")
    st.stop()

summary = artifacts.backtest.summary
latest_regime = artifacts.regimes.frame.dropna(how="all").iloc[-1]
latest_signal = artifacts.signals.frame.dropna(how="all").iloc[-1]
status = str(latest_regime.get("status", "TRADING DISABLED"))

st.title("VECM-ARB Research and Execution Infrastructure")
st.markdown('<span class="subtle">Cointegration research, adaptive hedge ratios, regime-aware signals, execution realism, and portfolio risk controls.</span>', unsafe_allow_html=True)

top_left, top_right = st.columns([0.72, 0.28])
with top_left:
    metric_cols = st.columns(6)
    metric_cols[0].metric("Equity", f"${summary.final_equity:,.0f}", f"{summary.total_return:.2%}")
    metric_cols[1].metric("Sharpe", metric_value(summary.sharpe))
    metric_cols[2].metric("Sortino", metric_value(summary.sortino))
    metric_cols[3].metric("Max DD", f"{summary.max_drawdown:.2%}")
    metric_cols[4].metric("Turnover", f"{summary.turnover:.1f}x")
    metric_cols[5].metric("Avg Gross", f"{summary.average_gross_exposure:.1%}")
with top_right:
    st.markdown('<div class="section-title">Regime State</div>', unsafe_allow_html=True)
    st.markdown(f'<span class="{status_class(status)}">{status}</span>', unsafe_allow_html=True)
    st.caption(f"Latest z-score {metric_value(float(latest_signal.get('zscore', np.nan)))} | Johansen rank {artifacts.johansen.rank}")

main_left, main_right = st.columns([0.58, 0.42])
with main_left:
    st.markdown('<div class="section-title">Strategy Monitor</div>', unsafe_allow_html=True)
    safe_plotly(ResearchPlotter.equity_curve, artifacts.backtest.equity, artifacts.backtest.drawdown)
    safe_plotly(ResearchPlotter.spread_with_signals, artifacts.signals.frame, artifacts.regimes.frame)
with main_right:
    st.markdown('<div class="section-title">Signal and Risk</div>', unsafe_allow_html=True)
    safe_plotly(ResearchPlotter.zscore, artifacts.signals.frame, artifacts.regimes.frame)
    safe_plotly(ResearchPlotter.risk_monitor, artifacts.backtest.risk, artifacts.backtest.rolling_var, artifacts.backtest.expected_shortfall)

diagnostic_tabs = st.tabs(["Research Diagnostics", "Cointegration Health", "Adaptive Hedge Ratios", "Execution Metrics", "Architecture"])

with diagnostic_tabs[0]:
    left, right = st.columns([0.44, 0.56])
    with left:
        diag = asdict(artifacts.residual_diagnostics)
        diagnostics = pd.DataFrame(
            {
                "value": {
                    "ADF p-value latest": artifacts.rolling_adf_pvalue.dropna().iloc[-1] if len(artifacts.rolling_adf_pvalue.dropna()) else np.nan,
                    "Johansen rank": artifacts.johansen.rank,
                    "Spread half-life": artifacts.spread.diagnostics.half_life,
                    "Hurst exponent": diag["hurst"],
                    "Residual autocorr 1": diag["autocorr_1"],
                    "Residual autocorr 5": diag["autocorr_5"],
                    "Ljung-Box p-value": diag["ljung_box_pvalue"],
                    "Beta stability latest": latest_regime.get("beta_stability", np.nan),
                }
            }
        )
        safe_dataframe(diagnostics)
        safe_dataframe(artifacts.validation.sensitivity if artifacts.validation else pd.DataFrame())
    with right:
        safe_plotly(ResearchPlotter.spread_distribution, artifacts.signals.frame)
        safe_plotly(ResearchPlotter.rolling_sharpe, artifacts.backtest.rolling_sharpe)

with diagnostic_tabs[1]:
    left, right = st.columns([0.60, 0.40])
    with left:
        safe_plotly(ResearchPlotter.cointegration_health, artifacts.regimes.frame, artifacts.rolling_adf_pvalue, artifacts.rolling_half_life)
    with right:
        safe_dataframe(artifacts.rolling_johansen.frame.tail(30))
        safe_dataframe(artifacts.validation.walk_forward if artifacts.validation else pd.DataFrame())

with diagnostic_tabs[2]:
    safe_plotly(ResearchPlotter.hedge_ratio_evolution, artifacts.rolling_hedge_ratios, artifacts.kalman_hedge)
    safe_plotly(ResearchPlotter.rolling_beta, artifacts.rolling_johansen.beta_history)

with diagnostic_tabs[3]:
    left, right = st.columns(2)
    with left:
        safe_plotly(ResearchPlotter.execution_costs, artifacts.backtest.execution)
    with right:
        safe_plotly(ResearchPlotter.exposure_heatmap, artifacts.backtest.weights)
    safe_dataframe(artifacts.backtest.execution.tail(40))

with diagnostic_tabs[4]:
    safe_plotly(ResearchPlotter.architecture_sankey)
    st.markdown(
        """
        <div class="subtle">
        The live architecture is designed around decoupled event streams: market data is collected asynchronously,
        published through Redis, consumed by research and signal services, transformed into constrained portfolio
        targets, and then replayed through execution simulation and backtesting before reaching the dashboard.
        </div>
        """,
        unsafe_allow_html=True,
    )

with st.expander("Raw Research Tables", expanded=False):
    tabs = st.tabs(["Johansen", "VECM Beta", "Signals", "Regimes", "Trades"])
    with tabs[0]:
        safe_dataframe(artifacts.johansen.trace_statistics.to_frame().join(artifacts.johansen.trace_critical_values))
    with tabs[1]:
        safe_dataframe(artifacts.vecm.beta)
    with tabs[2]:
        safe_dataframe(artifacts.signals.trades.tail(100))
    with tabs[3]:
        safe_dataframe(artifacts.regimes.frame.tail(120))
    with tabs[4]:
        safe_dataframe(artifacts.backtest.trades.tail(100))
