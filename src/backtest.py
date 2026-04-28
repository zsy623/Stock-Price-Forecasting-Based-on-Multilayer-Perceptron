from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, Optional

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-stockmixer")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/xdg-cache-stockmixer")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from data_pipeline import PriceBundle
from runtime import ensure_dir


MARKET_DISPLAY_NAMES = {
    "SP500": "S&P500",
}
MODEL_DISPLAY_NAMES = {
    "Linear": "Linear",
    "LSTM": "LSTM",
    "RSR": "RSR",
    "STHAN_SR": "STHAN-SR",
    "StockMixer": "StockMixer",
}
MODEL_PLOT_ORDER = ("StockMixer", "Linear", "LSTM", "RSR", "STHAN_SR")
MODEL_PLOT_COLORS = {
    "StockMixer": "#1f77b4",
    "Linear": "#ff7f0e",
    "LSTM": "#2ca02c",
    "RSR": "#d62728",
    "STHAN_SR": "#9467bd",
}
BENCHMARK_LABEL = "Buy and Hold"
BENCHMARK_COLOR = "black"


def _market_display_name(market_name: str) -> str:
    return MARKET_DISPLAY_NAMES.get(market_name, market_name)


def _model_display_name(model_name: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)


def _model_plot_color(model_name: str) -> Optional[str]:
    return MODEL_PLOT_COLORS.get(model_name)


def _ordered_model_names(model_names: Iterable[str]) -> list[str]:
    unique_names = list(dict.fromkeys(model_names))
    ordered_names = [model_name for model_name in MODEL_PLOT_ORDER if model_name in unique_names]
    remaining_names = sorted(model_name for model_name in unique_names if model_name not in MODEL_PLOT_ORDER)
    return [*ordered_names, *remaining_names]


def compute_realized_returns(prices: np.ndarray, steps: int) -> np.ndarray:
    returns = np.full_like(prices, np.nan, dtype=np.float64)
    if prices.shape[1] <= steps:
        return returns
    with np.errstate(divide="ignore", invalid="ignore"):
        returns[:, steps:] = (prices[:, steps:] - prices[:, :-steps]) / prices[:, :-steps]
    returns[~np.isfinite(returns)] = np.nan
    return returns


def forward_fill_prices(values: np.ndarray) -> np.ndarray:
    filled = values.copy().astype(np.float64)
    for row_index in range(filled.shape[0]):
        row = filled[row_index]
        valid = np.where(np.isfinite(row))[0]
        if len(valid) == 0:
            continue
        first_valid = valid[0]
        row[:first_valid] = row[first_valid]
        for column_index in range(first_valid + 1, len(row)):
            if not np.isfinite(row[column_index]):
                row[column_index] = row[column_index - 1]
    return filled


def _coerce_plot_dates(values: pd.Series) -> pd.DatetimeIndex:
    dates = pd.to_datetime(values, errors="coerce")
    if dates.isna().any():
        raise ValueError("Plotting dates contain invalid values.")
    return pd.DatetimeIndex(dates)


def _apply_quarterly_date_axis(ax: plt.Axes, dates: pd.DatetimeIndex) -> None:
    if dates.empty:
        return

    ax.set_xlim(dates.min(), dates.max())
    quarter_ticks = pd.date_range(
        start=dates.min().normalize(),
        end=dates.max().normalize(),
        freq="QS",
    )
    tick_positions = pd.DatetimeIndex([dates.min(), *quarter_ticks.tolist(), dates.max()]).unique()
    ax.set_xticks(tick_positions.sort_values())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    for label in ax.get_xticklabels():
        label.set_rotation(35)
        label.set_horizontalalignment("right")


def run_backtest(
    pred_return: np.ndarray,
    pred_mask: np.ndarray,
    price_bundle: PriceBundle,
    start_index: int,
    steps: int,
    top_k: int,
    initial_capital: float,
) -> pd.DataFrame:
    if pred_return.shape[1] == 0:
        raise ValueError("Backtest received no test-day predictions.")
    if start_index + pred_return.shape[1] > len(price_bundle.dates):
        raise ValueError("Backtest prediction window exceeds available price dates.")

    realized_returns = compute_realized_returns(price_bundle.prices, steps)
    capital = initial_capital
    rows = []

    for day_offset in range(pred_return.shape[1]):
        target_index = start_index + day_offset
        daily_realized = realized_returns[:, target_index]
        valid = pred_mask[:, day_offset] > 0.5
        valid &= np.isfinite(pred_return[:, day_offset])
        valid &= np.isfinite(daily_realized)

        if valid.any():
            candidate_indices = np.flatnonzero(valid)
            order = np.argsort(pred_return[candidate_indices, day_offset])[::-1]
            selected_indices = candidate_indices[order[: min(top_k, len(order))]]
            portfolio_return = float(np.mean(daily_realized[selected_indices]))
        else:
            selected_indices = np.asarray([], dtype=np.int64)
            portfolio_return = 0.0

        capital *= 1.0 + portfolio_return
        rows.append(
            {
                "day": day_offset,
                "target_index": int(target_index),
                "date": price_bundle.dates[target_index].strftime("%Y-%m-%d"),
                "selected_tickers": "|".join(
                    price_bundle.tickers[index] for index in selected_indices.tolist()
                ),
                "portfolio_return": portfolio_return,
                "nav": capital / initial_capital,
                "capital": capital,
                "profit_usd": capital - initial_capital,
                "selected_count": int(len(selected_indices)),
            }
        )

    return pd.DataFrame(rows)


def build_buy_and_hold_benchmark(
    price_bundle: PriceBundle,
    start_index: int,
    steps: int,
    initial_capital: float,
) -> pd.DataFrame:
    buy_index = start_index - steps
    if buy_index < 0:
        raise ValueError("Buy-and-hold benchmark needs at least one history day before the test start.")
    if start_index >= len(price_bundle.dates):
        raise ValueError("Benchmark start_index is outside the available price range.")

    filled_prices = forward_fill_prices(price_bundle.prices)
    buy_prices = filled_prices[:, buy_index]
    valid_positions = np.flatnonzero(np.isfinite(buy_prices) & (buy_prices > 0))
    if len(valid_positions) == 0:
        raise ValueError("No tradable tickers were available on the benchmark buy date.")

    allocation = initial_capital / float(len(valid_positions))
    quantities = allocation / buy_prices[valid_positions]

    rows = []
    previous_capital = initial_capital
    for target_index in range(start_index, filled_prices.shape[1]):
        current_prices = filled_prices[valid_positions, target_index]
        current_capital = float(np.sum(quantities * current_prices))
        daily_return = (current_capital / previous_capital) - 1.0 if previous_capital else 0.0
        rows.append(
            {
                "day": target_index - start_index,
                "target_index": int(target_index),
                "date": price_bundle.dates[target_index].strftime("%Y-%m-%d"),
                "benchmark_return": float(daily_return),
                "benchmark_nav": current_capital / initial_capital,
                "benchmark_capital": current_capital,
                "benchmark_profit_usd": current_capital - initial_capital,
                "benchmark_count": int(len(valid_positions)),
            }
        )
        previous_capital = current_capital

    return pd.DataFrame(rows)


def plot_model_backtest(
    path: Path,
    backtest_df: pd.DataFrame,
    benchmark_df: Optional[pd.DataFrame],
    market_name: str,
    model_name: str,
    initial_capital: float,
) -> None:
    ensure_dir(path.parent)
    model_dates = _coerce_plot_dates(backtest_df["date"])
    fig, ax = plt.subplots(figsize=(12, 7))
    model_label = _model_display_name(model_name)
    model_line = ax.plot(
        model_dates,
        backtest_df["capital"],
        label=model_label,
        linewidth=2,
        color=_model_plot_color(model_name),
    )[0]
    axis_dates = model_dates
    legend_handles = [model_line]
    legend_labels = [model_label]
    if benchmark_df is not None:
        benchmark_dates = _coerce_plot_dates(benchmark_df["date"])
        axis_dates = pd.DatetimeIndex(np.concatenate([model_dates, benchmark_dates]))
        benchmark_line = ax.plot(
            benchmark_dates,
            benchmark_df["benchmark_capital"],
            label=BENCHMARK_LABEL,
            linestyle="--",
            linewidth=2,
            color=BENCHMARK_COLOR,
        )[0]
        legend_handles.append(benchmark_line)
        legend_labels.append(BENCHMARK_LABEL)
    ax.axhline(initial_capital, color="black", linewidth=1, linestyle=":")
    ax.set_title(f"{_market_display_name(market_name)} Backtest: {model_label}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Capital (USD)")
    ax.grid(True, alpha=0.3)
    ax.legend(legend_handles, legend_labels)
    _apply_quarterly_date_axis(ax, axis_dates)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_market_overview(
    path: Path,
    market_name: str,
    backtests: Dict[str, pd.DataFrame],
    benchmark_df: Optional[pd.DataFrame],
) -> None:
    ensure_dir(path.parent)
    fig, ax = plt.subplots(figsize=(14, 8))
    all_dates = []
    legend_handles = []
    legend_labels = []
    for model_name in _ordered_model_names(backtests.keys()):
        frame = backtests[model_name]
        plot_dates = _coerce_plot_dates(frame["date"])
        all_dates.append(plot_dates)
        model_label = _model_display_name(model_name)
        line = ax.plot(
            plot_dates,
            frame["nav"],
            label=model_label,
            linewidth=2,
            color=_model_plot_color(model_name),
        )[0]
        legend_handles.append(line)
        legend_labels.append(model_label)
    if benchmark_df is not None:
        benchmark_dates = _coerce_plot_dates(benchmark_df["date"])
        all_dates.append(benchmark_dates)
        benchmark_line = ax.plot(
            benchmark_dates,
            benchmark_df["benchmark_nav"],
            label=BENCHMARK_LABEL,
            linestyle="--",
            linewidth=2,
            color=BENCHMARK_COLOR,
        )[0]
        legend_handles.append(benchmark_line)
        legend_labels.append(BENCHMARK_LABEL)
    ax.axhline(1.0, color="gray", linewidth=1, linestyle=":")
    ax.set_title(f"Net Asset Value curve on {_market_display_name(market_name)} testing set")
    ax.set_xlabel("Date")
    ax.set_ylabel("Net Asset Value")
    ax.grid(True, alpha=0.3)
    if legend_handles:
        ax.legend(legend_handles, legend_labels)
    if all_dates:
        _apply_quarterly_date_axis(ax, pd.DatetimeIndex(np.concatenate(all_dates)))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
