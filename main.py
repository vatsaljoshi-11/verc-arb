from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from src.ingestion.collectors import HistoricalDataCollector
from src.ingestion.binance import BinanceDownloaderConfig, BinanceHistoricalDownloader
from src.research.pipeline import run_offline_vecm_research
from src.utils.config import load_config
from src.utils.logging import get_logger


LOGGER = get_logger("vecm_arb.main")


def run_backtest(args: argparse.Namespace) -> None:
    artifacts = run_offline_vecm_research(
        n_bars=args.n_bars,
        seed=args.seed,
        rolling_window=args.z_window,
        entry_z=args.entry_z,
        initial_capital=args.initial_capital,
        include_validation=not args.skip_validation,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    artifacts.backtest.equity.to_csv(output_dir / "equity.csv")
    artifacts.signals.frame.to_csv(output_dir / "signals.csv")
    artifacts.target_weights.to_csv(output_dir / "target_weights.csv")
    artifacts.backtest.trades.to_csv(output_dir / "trades.csv", index=False)
    artifacts.backtest.execution.to_csv(output_dir / "execution.csv", index=False)
    artifacts.backtest.risk.to_csv(output_dir / "risk.csv")
    artifacts.vecm.beta.to_csv(output_dir / "vecm_beta.csv")
    artifacts.rolling_johansen.frame.to_csv(output_dir / "rolling_johansen.csv")
    artifacts.rolling_adf_pvalue.to_csv(output_dir / "rolling_adf_pvalue.csv")
    artifacts.rolling_half_life.to_csv(output_dir / "rolling_half_life.csv")
    if artifacts.validation is not None:
        artifacts.validation.walk_forward.to_csv(output_dir / "walk_forward.csv", index=False)
        artifacts.validation.sensitivity.to_csv(output_dir / "parameter_sensitivity.csv", index=False)

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(asdict(artifacts.backtest.summary), fh, indent=2)

    summary = artifacts.backtest.summary
    LOGGER.info("Offline VECM backtest complete")
    LOGGER.info("Final equity: $%.2f | Sharpe: %.2f | Max DD: %.2f%%", summary.final_equity, summary.sharpe, summary.max_drawdown * 100)
    LOGGER.info("Artifacts written to %s", output_dir)


async def download_history(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    downloader = BinanceHistoricalDownloader(
        BinanceDownloaderConfig(
            base_url=config.require("market.base_url"),
            interval=args.interval or config.require("market.interval"),
            request_limit=config.require("data.request_limit"),
            max_retries=config.require("data.max_retries"),
            retry_backoff_seconds=config.require("data.retry_backoff_seconds"),
        )
    )
    collector = HistoricalDataCollector(output_dir=config.path("data.raw_dir"), downloader=downloader)
    symbols = args.symbols or config.require("market.symbols")
    await collector.collect(symbols=symbols, start=args.start or config.require("data.start"), end=args.end)


def run_dashboard(args: argparse.Namespace) -> None:
    cmd = [sys.executable, "-m", "streamlit", "run", "src/dashboard/app.py", "--server.port", str(args.port)]
    LOGGER.info("Starting Streamlit dashboard at http://localhost:%s", args.port)
    subprocess.run(cmd, check=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VECM-ARB distributed statistical arbitrage research infrastructure")
    subparsers = parser.add_subparsers(dest="command", required=True)

    backtest = subparsers.add_parser("backtest", help="Run the offline synthetic VECM research pipeline")
    backtest.add_argument("--n-bars", type=int, default=1500)
    backtest.add_argument("--z-window", type=int, default=96)
    backtest.add_argument("--entry-z", type=float, default=2.0)
    backtest.add_argument("--seed", type=int, default=42)
    backtest.add_argument("--initial-capital", type=float, default=1_000_000.0)
    backtest.add_argument("--output-dir", default="data/processed/demo_backtest")
    backtest.add_argument("--skip-validation", action="store_true")
    backtest.set_defaults(func=run_backtest)

    download = subparsers.add_parser("download", help="Download Binance historical OHLCV data")
    download.add_argument("--config", default="configs/default.yaml")
    download.add_argument("--symbols", nargs="*")
    download.add_argument("--start")
    download.add_argument("--end")
    download.add_argument("--interval")
    download.set_defaults(func=lambda args: asyncio.run(download_history(args)))

    dashboard = subparsers.add_parser("dashboard", help="Launch the Streamlit research dashboard")
    dashboard.add_argument("--port", type=int, default=8501)
    dashboard.set_defaults(func=run_dashboard)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
