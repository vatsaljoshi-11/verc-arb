from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.research.pipeline import run_offline_vecm_research


if __name__ == "__main__":
    artifacts = run_offline_vecm_research()
    print(artifacts.backtest.summary)
    print(artifacts.vecm.beta)

