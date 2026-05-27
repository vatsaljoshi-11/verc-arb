from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

pio.templates.default = "plotly_dark"


class ResearchPlotter:
    """Publication-quality research visualizations for spreads, risk, and PnL."""

    COLORS = {
        "cyan": "#38bdf8",
        "blue": "#60a5fa",
        "green": "#22c55e",
        "amber": "#f59e0b",
        "red": "#ef4444",
        "violet": "#a78bfa",
        "muted": "#94a3b8",
        "panel": "#111827",
    }

    @classmethod
    def _layout(cls, fig: go.Figure, title: str, height: int = 380) -> go.Figure:
        fig.update_layout(
            title=title,
            height=height,
            margin=dict(l=42, r=28, t=52, b=34),
            paper_bgcolor="#0b0f14",
            plot_bgcolor="#0b0f14",
            font=dict(color="#d7dee9", family="Inter, Arial, sans-serif"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig.update_xaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
        fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False)
        return fig

    @classmethod
    def spread_with_signals(cls, signal_frame: pd.DataFrame, regimes: pd.DataFrame | None = None) -> go.Figure:
        frame = signal_frame.copy()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=frame.index, y=pd.to_numeric(frame["spread"], errors="coerce"), name="Spread", line=dict(color=cls.COLORS["cyan"], width=1.6)))
        entries = frame[frame["action"].str.startswith("enter", na=False)]
        exits = frame[frame["action"].str.contains("exit", na=False)]
        fig.add_trace(go.Scatter(x=entries.index, y=entries["spread"], mode="markers", name="Entries", marker=dict(color=cls.COLORS["green"], size=8, symbol="triangle-up")))
        fig.add_trace(go.Scatter(x=exits.index, y=exits["spread"], mode="markers", name="Exits", marker=dict(color=cls.COLORS["amber"], size=8, symbol="x")))
        cls._add_regime_shading(fig, regimes)
        return cls._layout(fig, "Equilibrium Spread With Trade Events", 430)

    @classmethod
    def zscore(cls, signal_frame: pd.DataFrame, regimes: pd.DataFrame | None = None) -> go.Figure:
        frame = signal_frame.copy()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=frame.index, y=pd.to_numeric(frame["zscore"], errors="coerce"), name="Z-score", line=dict(color=cls.COLORS["violet"], width=1.4)))
        threshold = pd.to_numeric(frame["entry_threshold"], errors="coerce")
        fig.add_trace(go.Scatter(x=frame.index, y=threshold, name="+Entry", line=dict(color=cls.COLORS["red"], dash="dash", width=1)))
        fig.add_trace(go.Scatter(x=frame.index, y=-threshold, name="-Entry", line=dict(color=cls.COLORS["red"], dash="dash", width=1)))
        fig.add_hline(y=0, line_width=1, line_dash="dot", line_color=cls.COLORS["muted"])
        cls._add_regime_shading(fig, regimes)
        return cls._layout(fig, "Adaptive Spread Z-score", 360)

    @classmethod
    def equity_curve(cls, equity: pd.Series, drawdown: pd.Series | None = None) -> go.Figure:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.68, 0.32])
        fig.add_trace(go.Scatter(x=equity.index, y=equity, name="Equity", line=dict(color=cls.COLORS["cyan"], width=1.8)), row=1, col=1)
        if drawdown is not None:
            fig.add_trace(go.Scatter(x=drawdown.index, y=drawdown, name="Drawdown", line=dict(color=cls.COLORS["red"], width=1), fill="tozeroy"), row=2, col=1)
            fig.update_yaxes(tickformat=".0%", row=2, col=1)
        return cls._layout(fig, "Equity Curve and Drawdown", 450)

    @classmethod
    def rolling_sharpe(cls, rolling_sharpe: pd.Series) -> go.Figure:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rolling_sharpe.index, y=rolling_sharpe, name="Rolling Sharpe", line=dict(color=cls.COLORS["green"], width=1.4)))
        fig.add_hline(y=0, line_dash="dot", line_color=cls.COLORS["muted"])
        return cls._layout(fig, "Rolling Sharpe", 320)

    @classmethod
    def correlation_heatmap(cls, returns: pd.DataFrame) -> go.Figure:
        corr = returns.corr()
        fig = go.Figure(data=go.Heatmap(z=corr.to_numpy(), x=corr.columns, y=corr.index, colorscale="RdBu", zmin=-1, zmax=1, colorbar=dict(title="Corr")))
        return cls._layout(fig, "Return Correlation Heatmap", 400)

    @classmethod
    def rolling_beta(cls, beta_history: pd.DataFrame) -> go.Figure:
        fig = go.Figure()
        for column in beta_history.columns:
            fig.add_trace(go.Scatter(x=beta_history.index, y=beta_history[column], name=column, mode="lines"))
        return cls._layout(fig, "Rolling Johansen Beta Stability", 380)

    @classmethod
    def hedge_ratio_evolution(cls, hedge_ratios: pd.DataFrame, kalman: pd.DataFrame) -> go.Figure:
        fig = go.Figure()
        for column in hedge_ratios.columns:
            if column in {"intercept", "r_squared"}:
                continue
            fig.add_trace(go.Scatter(x=hedge_ratios.index, y=hedge_ratios[column], name=f"Rolling OLS {column}", line=dict(width=1.2)))
        if not kalman.empty and "hedge_ratio" in kalman:
            fig.add_trace(go.Scatter(x=kalman.index, y=kalman["hedge_ratio"], name="Kalman BTC/ETH", line=dict(color=cls.COLORS["amber"], width=1.6)))
        return cls._layout(fig, "Adaptive Hedge Ratio Evolution", 380)

    @classmethod
    def cointegration_health(cls, regimes: pd.DataFrame, rolling_adf: pd.Series, rolling_half_life: pd.Series) -> go.Figure:
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04)
        if "cointegration_rank" in regimes:
            fig.add_trace(go.Scatter(x=regimes.index, y=regimes["cointegration_rank"], name="Rank", line=dict(color=cls.COLORS["cyan"])), row=1, col=1)
        fig.add_trace(go.Scatter(x=rolling_adf.index, y=rolling_adf, name="ADF p-value", line=dict(color=cls.COLORS["amber"])), row=2, col=1)
        fig.add_hline(y=0.10, row=2, col=1, line_dash="dash", line_color=cls.COLORS["red"])
        fig.add_trace(go.Scatter(x=rolling_half_life.index, y=rolling_half_life, name="Half-life", line=dict(color=cls.COLORS["green"])), row=3, col=1)
        fig.update_yaxes(title_text="Rank", row=1, col=1)
        fig.update_yaxes(title_text="ADF", row=2, col=1)
        fig.update_yaxes(title_text="Bars", row=3, col=1)
        return cls._layout(fig, "Cointegration Health Monitor", 500)

    @classmethod
    def spread_distribution(cls, signal_frame: pd.DataFrame) -> go.Figure:
        z = pd.to_numeric(signal_frame["zscore"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=z, nbinsx=60, marker_color=cls.COLORS["violet"], opacity=0.78, name="Z-score"))
        fig.add_vline(x=0, line_dash="dot", line_color=cls.COLORS["muted"])
        return cls._layout(fig, "Z-score Distribution", 330)

    @classmethod
    def risk_monitor(cls, risk: pd.DataFrame, var: pd.Series, es: pd.Series) -> go.Figure:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06)
        if not risk.empty:
            fig.add_trace(go.Scatter(x=risk.index, y=risk["gross_exposure"], name="Gross Exposure", line=dict(color=cls.COLORS["cyan"])), row=1, col=1)
            fig.add_trace(go.Scatter(x=risk.index, y=risk["risk_scale"], name="Risk Scale", line=dict(color=cls.COLORS["green"])), row=1, col=1)
        fig.add_trace(go.Scatter(x=var.index, y=var, name="VaR", line=dict(color=cls.COLORS["amber"])), row=2, col=1)
        fig.add_trace(go.Scatter(x=es.index, y=es, name="Expected Shortfall", line=dict(color=cls.COLORS["red"])), row=2, col=1)
        fig.update_yaxes(tickformat=".0%", row=2, col=1)
        return cls._layout(fig, "Risk Monitor", 420)

    @classmethod
    def execution_costs(cls, execution: pd.DataFrame) -> go.Figure:
        fig = go.Figure()
        if execution.empty:
            return cls._layout(fig, "Execution Cost Decomposition", 330)
        frame = execution.set_index("timestamp") if "timestamp" in execution.columns else execution
        for column, color in [
            ("maker_fee_usd", cls.COLORS["blue"]),
            ("taker_fee_usd", cls.COLORS["violet"]),
            ("spread_cost_usd", cls.COLORS["amber"]),
            ("slippage_usd", cls.COLORS["red"]),
            ("impact_usd", cls.COLORS["green"]),
            ("latency_cost_usd", cls.COLORS["muted"]),
        ]:
            if column in frame:
                fig.add_trace(go.Bar(x=frame.index, y=frame[column], name=column.replace("_usd", "").replace("_", " "), marker_color=color))
        fig.update_layout(barmode="stack")
        return cls._layout(fig, "Execution Cost Decomposition", 360)

    @classmethod
    def exposure_heatmap(cls, weights: pd.DataFrame) -> go.Figure:
        frame = weights.tail(min(350, len(weights))).T
        fig = go.Figure(data=go.Heatmap(z=frame.to_numpy(), x=frame.columns, y=frame.index, colorscale="RdBu", zmid=0, colorbar=dict(title="Weight")))
        return cls._layout(fig, "Exposure Heatmap", 340)

    @classmethod
    def architecture_sankey(cls) -> go.Figure:
        labels = [
            "Binance Feed",
            "Async Collector",
            "Redis Pub/Sub",
            "Econometric Engine",
            "Signal Engine",
            "Portfolio Optimizer",
            "Execution Simulator",
            "Backtester",
            "Dashboard",
        ]
        fig = go.Figure(
            data=[
                go.Sankey(
                    node=dict(pad=18, thickness=16, line=dict(color="#243244", width=0.5), label=labels, color=["#1f2937"] * len(labels)),
                    link=dict(source=list(range(len(labels) - 1)), target=list(range(1, len(labels))), value=[1] * (len(labels) - 1), color="rgba(56,189,248,0.28)"),
                )
            ]
        )
        return cls._layout(fig, "System Architecture", 360)

    @staticmethod
    def _add_regime_shading(fig: go.Figure, regimes: pd.DataFrame | None) -> None:
        if regimes is None or regimes.empty or "tradable" not in regimes:
            return
        disabled = (~regimes["tradable"].fillna(False)).astype(int)
        starts = disabled[(disabled.diff() == 1) | ((disabled == 1) & (disabled.shift(1).isna()))].index
        ends = disabled[(disabled.diff() == -1)].index
        if len(ends) < len(starts):
            ends = ends.append(pd.Index([regimes.index[-1]]))
        for start, end in zip(starts[:40], ends[:40], strict=False):
            fig.add_vrect(x0=start, x1=end, fillcolor="rgba(239,68,68,0.08)", line_width=0, layer="below")


class MatplotlibReportPlotter:
    """Static plots for notebooks and exported research reports."""

    @staticmethod
    def drawdown_curve(drawdown: pd.Series) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(10, 3))
        drawdown.plot(ax=ax, color="#d62728")
        ax.fill_between(drawdown.index, drawdown.values, 0, color="#d62728", alpha=0.25)
        ax.set_title("Drawdown")
        ax.set_ylabel("Drawdown")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        return fig

