from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backtest import build_buy_and_hold_benchmark, plot_market_overview
from configuration import (
    AVAILABLE_MARKETS,
    AVAILABLE_MODELS,
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATASET_DIR,
    DEFAULT_LOG_DIR,
    DEFAULT_RESULT_DIR,
    DEFAULT_RSR_DATA_DIR,
    DEFAULT_SP500_RAW_DIR,
    MARKET_CONFIGS,
    load_training_config,
    normalize_market_names,
    normalize_model_names,
    resolve_experiment_spec,
)
from data_pipeline import build_real_price_bundle, build_training_data, load_market_data
from engine import run_model_experiment
from runtime import ExperimentLogger, ensure_dir, fatal_exit, resolve_device, write_json


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train StockMixer models with per-market/per-model YAML configuration."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--markets", nargs="+", default=list(AVAILABLE_MARKETS))
    parser.add_argument("--models", nargs="+", default=list(AVAILABLE_MODELS))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--learning-rate", dest="learning_rate", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--top-k", dest="top_k", type=int, default=None)
    parser.add_argument("--initial-capital", dest="initial_capital", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--relation-name", default="sector")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--raw-rsr-dir", type=Path, default=DEFAULT_RSR_DATA_DIR)
    parser.add_argument("--raw-rsr-subdir", default="2013-01-01")
    parser.add_argument("--sp500-raw-dir", type=Path, default=DEFAULT_SP500_RAW_DIR)
    return parser


def main() -> None:
    context = "startup"
    try:
        parser = build_arg_parser()
        args = parser.parse_args()

        args.markets = normalize_market_names(args.markets)
        args.models = normalize_model_names(args.models)
        args.config = args.config.resolve()
        args.dataset_dir = args.dataset_dir.resolve()
        args.result_dir = args.result_dir.resolve()
        args.log_dir = args.log_dir.resolve()
        args.raw_rsr_dir = args.raw_rsr_dir.resolve()
        args.sp500_raw_dir = args.sp500_raw_dir.resolve()

        config_payload = load_training_config(args.config)

        ensure_dir(args.result_dir)
        ensure_dir(args.log_dir)
        device = resolve_device(args.device)
        summary_rows = []

        for market_name in args.markets:
            context = f"loading market data for {market_name}"
            market_config = MARKET_CONFIGS[market_name]
            market_data = load_market_data(market_config, args.dataset_dir)

            context = f"loading local prices for {market_name}"
            with ExperimentLogger(args.log_dir / "backtest" / market_name / "price_loading.log") as market_logger:
                price_bundle = build_real_price_bundle(
                    market_name=market_name,
                    config=market_config,
                    trade_dates=market_data.trade_dates,
                    raw_rsr_dir=args.raw_rsr_dir,
                    raw_rsr_subdir=args.raw_rsr_subdir,
                    sp500_raw_dir=args.sp500_raw_dir,
                    logger=market_logger,
                )

            benchmark_dir = args.result_dir / "backtest_summary"
            ensure_dir(benchmark_dir)
            market_curves = {}
            shared_benchmark_df = None
            shared_benchmark_key = None
            has_shared_benchmark = True

            for model_name in args.models:
                context = f"resolving experiment market={market_name} model={model_name}"
                spec = resolve_experiment_spec(config_payload, market_name, model_name, args)

                context = f"building training tensors market={market_name} model={model_name}"
                training_data = build_training_data(market_data, spec.trainer.steps)

                context = f"building benchmark market={market_name} model={model_name}"
                benchmark_df = build_buy_and_hold_benchmark(
                    price_bundle=price_bundle,
                    start_index=market_config.test_index,
                    steps=spec.trainer.steps,
                    initial_capital=spec.trainer.initial_capital,
                )
                benchmark_key = (spec.trainer.steps, spec.trainer.initial_capital)
                if shared_benchmark_key is None:
                    shared_benchmark_key = benchmark_key
                    shared_benchmark_df = benchmark_df
                elif benchmark_key != shared_benchmark_key:
                    has_shared_benchmark = False

                context = f"running experiment market={market_name} model={model_name}"
                result = run_model_experiment(
                    spec=spec,
                    training_data=training_data,
                    price_bundle=price_bundle,
                    benchmark_df=benchmark_df,
                    dataset_dir=args.dataset_dir,
                    result_dir=args.result_dir,
                    log_dir=args.log_dir,
                    relation_name=args.relation_name,
                    device=device,
                )

                summary = dict(result["summary"])
                summary["status"] = "ok"
                summary_rows.append(summary)
                market_curves[model_name] = result["curve"]

            if has_shared_benchmark and shared_benchmark_df is not None:
                shared_benchmark_df.to_csv(benchmark_dir / f"{market_name}_benchmark.csv", index=False)

            if market_curves:
                context = f"plotting market overview for {market_name}"
                plot_market_overview(
                    path=benchmark_dir / f"{market_name}_all_models_backtest.png",
                    market_name=market_name,
                    backtests=market_curves,
                    benchmark_df=shared_benchmark_df if has_shared_benchmark else None,
                )

        summary_df = pd.DataFrame(summary_rows)
        summary_dir = args.result_dir / "backtest_summary"
        ensure_dir(summary_dir)
        summary_df.to_csv(summary_dir / "summary.csv", index=False)
        write_json(summary_dir / "summary.json", {"results": summary_rows})

        if not summary_df.empty:
            print("\nCompleted backtests:")
            print(
                summary_df[
                    ["market", "model", "final_capital", "profit_usd", "cumulative_return"]
                ].to_string(index=False)
            )
    except Exception as exc:
        fatal_exit(context, exc)


if __name__ == "__main__":
    main()
