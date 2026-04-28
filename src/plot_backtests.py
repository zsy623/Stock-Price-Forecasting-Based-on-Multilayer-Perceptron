from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from backtest import plot_market_overview, plot_model_backtest
from configuration import (
    AVAILABLE_MARKETS,
    AVAILABLE_MODELS,
    DEFAULT_RESULT_DIR,
    normalize_market_names,
    normalize_model_names,
)

DEFAULT_INITIAL_CAPITAL = 10000.0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Regenerate backtest charts from existing CSV and JSON outputs."
    )
    parser.add_argument("--markets", nargs="+", default=list(AVAILABLE_MARKETS))
    parser.add_argument("--models", nargs="+", default=list(AVAILABLE_MODELS))
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument(
        "--overview-only",
        action="store_true",
        help="Only regenerate market overview charts and skip per-model backtest curves.",
    )
    return parser


def normalize_selection(values: Iterable[str], normalizer) -> list[str]:
    return list(dict.fromkeys(normalizer(values)))


def load_csv_frame(path: Path, required_columns: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing CSV file: {path}")

    frame = pd.read_csv(path)
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(f"CSV file {path} is missing required columns: {missing_columns}")
    if frame.empty:
        raise ValueError(f"CSV file is empty: {path}")
    return frame


def load_initial_capital(metrics_path: Path) -> float:
    if not metrics_path.exists():
        return DEFAULT_INITIAL_CAPITAL

    with metrics_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    trainer_config = payload.get("resolved_config", {}).get("trainer", {})
    initial_capital = trainer_config.get("initial_capital", DEFAULT_INITIAL_CAPITAL)
    return float(initial_capital)


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    result_dir = args.result_dir.resolve()
    markets = normalize_selection(args.markets, normalize_market_names)
    models = normalize_selection(args.models, normalize_model_names)

    summary_dir = result_dir / "backtest_summary"

    for market_name in markets:
        print(f"[{market_name}] Regenerating charts.")
        benchmark_path = summary_dir / f"{market_name}_benchmark.csv"
        benchmark_df = None

        if benchmark_path.exists():
            benchmark_df = load_csv_frame(
                benchmark_path,
                {"date", "benchmark_capital", "benchmark_nav"},
            )
        else:
            print(f"[{market_name}] Benchmark CSV not found, model charts will omit buy-and-hold.")

        market_curves = {}
        for model_name in models:
            experiment_dir = result_dir / model_name / market_name
            backtest_csv_path = experiment_dir / "daily_backtest.csv"
            metrics_path = experiment_dir / "backtest_metrics.json"

            if not backtest_csv_path.exists():
                print(f"[{market_name}] Skipping {model_name}: missing {backtest_csv_path}.")
                continue

            try:
                backtest_df = load_csv_frame(
                    backtest_csv_path,
                    {"date", "capital", "nav"},
                )
            except Exception as exc:
                print(f"[{market_name}] Skipping {model_name}: {exc}")
                continue

            initial_capital = load_initial_capital(metrics_path)
            output_path = experiment_dir / "backtest_curve.png"

            if not args.overview_only:
                plot_model_backtest(
                    path=output_path,
                    backtest_df=backtest_df,
                    benchmark_df=benchmark_df,
                    market_name=market_name,
                    model_name=model_name,
                    initial_capital=initial_capital,
                )
                print(f"[{market_name}] Wrote {output_path}.")
            market_curves[model_name] = backtest_df

        if not market_curves:
            print(f"[{market_name}] No model curves were available.")
            continue

        overview_path = summary_dir / f"{market_name}_all_models_backtest.png"
        plot_market_overview(
            path=overview_path,
            market_name=market_name,
            backtests=market_curves,
            benchmark_df=benchmark_df,
        )
        print(f"[{market_name}] Wrote {overview_path}.")


if __name__ == "__main__":
    main()
