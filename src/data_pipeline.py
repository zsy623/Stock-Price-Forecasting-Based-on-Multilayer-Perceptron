from __future__ import annotations

import csv
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from configuration import MarketConfig, SP500_BASELINE_FALLBACK
from runtime import ExperimentLogger


@dataclass
class MarketData:
    eod_data: np.ndarray
    mask_data: np.ndarray
    price_data: np.ndarray
    trade_dates: int


@dataclass
class TrainingData:
    eod_data: np.ndarray
    mask_data: np.ndarray
    gt_data: np.ndarray
    price_data: np.ndarray
    trade_dates: int


@dataclass
class RelationInputs:
    relation_tensor: Optional[torch.Tensor] = None
    hyp_input: Optional[torch.Tensor] = None


@dataclass
class PriceBundle:
    tickers: List[str]
    dates: pd.DatetimeIndex
    prices: np.ndarray
    source_by_ticker: List[str]


def read_single_column_csv(path: Path) -> List[str]:
    rows: List[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if row and row[0].strip():
                rows.append(row[0].strip())
    return rows


def read_date_lines(path: Path) -> pd.DatetimeIndex:
    values = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                values.append(pd.Timestamp(text).normalize())
    return pd.DatetimeIndex(values)


def _load_pickle_array(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        return np.asarray(pickle.load(handle), dtype=np.float32)


def load_market_data(config: MarketConfig, dataset_dir: Path) -> MarketData:
    market_dir = dataset_dir / config.name
    if not market_dir.exists():
        raise FileNotFoundError(f"Missing market dataset directory: {market_dir}")

    if config.name == "SP500":
        data_path = market_dir / "SP500.npy"
        if not data_path.exists():
            raise FileNotFoundError(f"Missing SP500 tensor: {data_path}")
        eod_data = np.load(data_path).astype(np.float32)
        eod_data = eod_data[:, config.sp500_raw_offset :, :]
        price_data = eod_data[:, :, -1]
        mask_data = np.ones_like(price_data, dtype=np.float32)
    else:
        eod_data = _load_pickle_array(market_dir / "eod_data.pkl")
        mask_data = _load_pickle_array(market_dir / "mask_data.pkl")
        price_data = _load_pickle_array(market_dir / "price_data.pkl")

    if eod_data.shape[0] != config.stock_num:
        raise ValueError(
            f"{config.name} training data stock count mismatch: {eod_data.shape[0]} != {config.stock_num}"
        )
    if eod_data.shape[2] != config.fea_num:
        raise ValueError(
            f"{config.name} feature count mismatch: {eod_data.shape[2]} != {config.fea_num}"
        )
    if mask_data.shape != price_data.shape:
        raise ValueError(
            f"{config.name} mask/price shape mismatch: {mask_data.shape} != {price_data.shape}"
        )
    if eod_data.shape[:2] != price_data.shape:
        raise ValueError(
            f"{config.name} EOD/price date shape mismatch: {eod_data.shape[:2]} != {price_data.shape}"
        )

    return MarketData(
        eod_data=eod_data,
        mask_data=mask_data,
        price_data=price_data,
        trade_dates=price_data.shape[1],
    )


def compute_ground_truth(price_data: np.ndarray, mask_data: np.ndarray, steps: int) -> np.ndarray:
    if steps <= 0:
        raise ValueError("steps must be > 0")

    gt_data = np.zeros_like(price_data, dtype=np.float32)
    if price_data.shape[1] <= steps:
        raise ValueError(
            f"steps={steps} is too large for the available trade dates: {price_data.shape[1]}"
        )

    current_prices = price_data[:, steps:]
    previous_prices = price_data[:, :-steps]
    current_mask = mask_data[:, steps:] > 0.5
    previous_mask = mask_data[:, :-steps] > 0.5
    valid = current_mask & previous_mask

    with np.errstate(divide="ignore", invalid="ignore"):
        returns = (current_prices - previous_prices) / previous_prices
    returns = np.where(valid & np.isfinite(returns), returns, 0.0)
    gt_data[:, steps:] = returns.astype(np.float32)
    return gt_data


def build_training_data(market_data: MarketData, steps: int) -> TrainingData:
    gt_data = compute_ground_truth(market_data.price_data, market_data.mask_data, steps)
    return TrainingData(
        eod_data=market_data.eod_data,
        mask_data=market_data.mask_data,
        gt_data=gt_data,
        price_data=market_data.price_data,
        trade_dates=market_data.trade_dates,
    )


def get_batch(
    data: TrainingData,
    config: MarketConfig,
    steps: int,
    offset: int,
) -> tuple[np.ndarray, ...]:
    seq_len = config.lookback_length
    max_offset = data.trade_dates - seq_len - steps
    if offset < 0 or offset > max_offset:
        raise ValueError(
            f"Batch offset {offset} is out of range for {config.name}: max valid offset is {max_offset}"
        )

    mask_batch = np.min(data.mask_data[:, offset : offset + seq_len + steps], axis=1)
    return (
        data.eod_data[:, offset : offset + seq_len, :],
        np.expand_dims(mask_batch, axis=1),
        np.expand_dims(data.price_data[:, offset + seq_len - 1], axis=1),
        np.expand_dims(data.gt_data[:, offset + seq_len + steps - 1], axis=1),
    )


def build_incidence_matrix(relation_tensor: np.ndarray) -> np.ndarray:
    if relation_tensor.ndim == 2:
        return relation_tensor.astype(np.float32)

    node_count = relation_tensor.shape[0]
    relation_count = relation_tensor.shape[2]
    hyperedges = set()

    for relation_index in range(relation_count):
        relation_slice = relation_tensor[:, :, relation_index]
        for source_index in range(node_count):
            connected = np.where(relation_slice[source_index, :] == 1)[0]
            if len(connected) == 0:
                continue
            edge = tuple(sorted(set([source_index] + connected.tolist())))
            if len(edge) > 1:
                hyperedges.add(edge)

    incidence = np.zeros((node_count, len(hyperedges)), dtype=np.float32)
    for edge_index, edge_nodes in enumerate(hyperedges):
        for node_index in edge_nodes:
            incidence[node_index, edge_index] = 1.0
    return incidence


def load_relation_inputs(
    model_name: str,
    market_name: str,
    config: MarketConfig,
    dataset_dir: Path,
    relation_name: str,
    device: torch.device,
) -> RelationInputs:
    if model_name not in {"RSR", "STHAN_SR"}:
        return RelationInputs()

    relation_path = (
        dataset_dir / "relation" / relation_name / f"{market_name}_{relation_name}_industry_relation.npy"
    )
    if not relation_path.exists():
        raise FileNotFoundError(f"Missing relation file: {relation_path}")

    relation_array = np.load(relation_path)
    if relation_array.shape[0] != config.stock_num:
        raise ValueError(
            f"Relation stock count mismatch for {market_name}: {relation_array.shape[0]} != {config.stock_num}"
        )

    if model_name == "RSR":
        return RelationInputs(
            relation_tensor=torch.as_tensor(relation_array, dtype=torch.float32, device=device)
        )

    try:
        from scipy import sparse
        from torch_geometric import utils
    except ImportError as exc:
        raise ImportError("STHAN_SR requires scipy and torch_geometric to be installed.") from exc

    incidence = build_incidence_matrix(relation_array)
    incidence_sparse = sparse.coo_matrix(incidence)
    hyp_input = utils.from_scipy_sparse_matrix(incidence_sparse)[0].to(device)
    return RelationInputs(hyp_input=hyp_input)


def resolve_sp500_baseline_path(sp500_raw_dir: Path) -> Path:
    candidate = sp500_raw_dir / "baseline_data_sp500.npy"
    if candidate.exists():
        return candidate
    if SP500_BASELINE_FALLBACK.exists():
        return SP500_BASELINE_FALLBACK
    raise FileNotFoundError("Could not find baseline_data_sp500.npy for SP500.")


def choose_sp500_price_column(frame: pd.DataFrame) -> str:
    lowered = {str(column).lower().replace(" ", ""): column for column in frame.columns}
    for candidate in ("adjclose", "close"):
        if candidate in lowered:
            return lowered[candidate]
    raise KeyError(f"SP500 baseline frame does not contain close/adjclose columns: {frame.columns!r}")


def load_nyse_nasdaq_local_prices(
    market_name: str,
    config: MarketConfig,
    trade_dates: int,
    raw_rsr_dir: Path,
    raw_rsr_subdir: str,
) -> PriceBundle:
    ticker_path = raw_rsr_dir / f"{market_name}_tickers_qualify_dr-0.98_min-5_smooth.csv"
    date_path = raw_rsr_dir / f"{market_name}_aver_line_dates.csv"
    tickers = read_single_column_csv(ticker_path)[: config.stock_num]
    if len(tickers) != config.stock_num:
        raise ValueError(f"{market_name} ticker count mismatch: {len(tickers)} != {config.stock_num}")

    all_dates = read_date_lines(date_path)
    start_marker = pd.Timestamp(raw_rsr_subdir).normalize()
    aligned_dates = all_dates[all_dates >= start_marker]
    if len(aligned_dates) < trade_dates:
        raise ValueError(
            f"{market_name} has fewer raw dates than training dates: {len(aligned_dates)} < {trade_dates}"
        )
    dates = aligned_dates[:trade_dates]

    prices = np.full((config.stock_num, trade_dates), np.nan, dtype=np.float64)
    sources = ["missing"] * config.stock_num
    raw_dir = raw_rsr_dir / raw_rsr_subdir

    for stock_index, ticker in enumerate(tickers):
        csv_path = raw_dir / f"{market_name}_{ticker}_1.csv"
        if not csv_path.exists():
            continue
        series = np.genfromtxt(csv_path, delimiter=",", dtype=np.float64)
        if series.ndim == 1:
            series = np.expand_dims(series, axis=0)
        close_series = series[:, -1]
        close_series[np.isclose(close_series, -1234.0)] = np.nan
        close_series = close_series[:trade_dates]
        prices[stock_index, : len(close_series)] = close_series
        if np.isfinite(close_series).any():
            sources[stock_index] = "local"

    return PriceBundle(tickers=tickers, dates=dates, prices=prices, source_by_ticker=sources)


def load_sp500_local_prices(
    config: MarketConfig,
    trade_dates: int,
    sp500_raw_dir: Path,
) -> PriceBundle:
    baseline_path = resolve_sp500_baseline_path(sp500_raw_dir)
    baseline = np.load(baseline_path, allow_pickle=True).item()
    if not isinstance(baseline, dict):
        raise ValueError(f"Unexpected SP500 baseline type: {type(baseline)!r}")

    tickers = list(map(str, baseline.keys()))
    if len(tickers) != config.stock_num:
        raise ValueError(f"SP500 ticker count mismatch: {len(tickers)} != {config.stock_num}")

    first_frame = baseline[tickers[0]]
    if not isinstance(first_frame, pd.DataFrame):
        raise ValueError("SP500 baseline data is expected to store pandas DataFrames.")

    full_dates = pd.to_datetime(first_frame.index).tz_localize(None).normalize()
    start_index = config.sp500_raw_offset
    end_index = start_index + trade_dates
    dates = pd.DatetimeIndex(full_dates[start_index:end_index])
    if len(dates) != trade_dates:
        raise ValueError(f"SP500 date length mismatch: {len(dates)} != {trade_dates}")

    prices = np.full((config.stock_num, trade_dates), np.nan, dtype=np.float64)
    sources = ["missing"] * config.stock_num

    for stock_index, ticker in enumerate(tickers):
        frame = baseline[ticker]
        price_column = choose_sp500_price_column(frame)
        series = pd.Series(frame[price_column].to_numpy(dtype=float), index=full_dates)
        values = series.iloc[start_index:end_index].to_numpy(dtype=np.float64)
        prices[stock_index, : len(values)] = values
        if np.isfinite(values).any():
            sources[stock_index] = "local"

    return PriceBundle(tickers=tickers, dates=dates, prices=prices, source_by_ticker=sources)


def validate_price_bundle(bundle: PriceBundle, config: MarketConfig, trade_dates: int) -> None:
    if len(bundle.tickers) != config.stock_num:
        raise ValueError(
            f"{config.name} price ticker count mismatch: {len(bundle.tickers)} != {config.stock_num}"
        )
    if len(bundle.dates) != trade_dates:
        raise ValueError(
            f"{config.name} price date count mismatch: {len(bundle.dates)} != {trade_dates}"
        )
    if bundle.prices.shape != (config.stock_num, trade_dates):
        raise ValueError(
            f"{config.name} price matrix shape mismatch: {bundle.prices.shape} != {(config.stock_num, trade_dates)}"
        )
    if len(bundle.source_by_ticker) != config.stock_num:
        raise ValueError(
            f"{config.name} price source count mismatch: {len(bundle.source_by_ticker)} != {config.stock_num}"
        )


def summarize_sources(source_by_ticker: List[str]) -> Dict[str, int]:
    summary: Dict[str, int] = {}
    for source_name in source_by_ticker:
        summary[source_name] = summary.get(source_name, 0) + 1
    return summary


def build_real_price_bundle(
    market_name: str,
    config: MarketConfig,
    trade_dates: int,
    raw_rsr_dir: Path,
    raw_rsr_subdir: str,
    sp500_raw_dir: Path,
    logger: ExperimentLogger,
) -> PriceBundle:
    if market_name in {"NASDAQ", "NYSE"}:
        bundle = load_nyse_nasdaq_local_prices(
            market_name=market_name,
            config=config,
            trade_dates=trade_dates,
            raw_rsr_dir=raw_rsr_dir,
            raw_rsr_subdir=raw_rsr_subdir,
        )
    else:
        bundle = load_sp500_local_prices(
            config=config,
            trade_dates=trade_dates,
            sp500_raw_dir=sp500_raw_dir,
        )

    validate_price_bundle(bundle, config, trade_dates)
    logger.info(
        f"[{market_name}] Loaded local price matrix with shape {bundle.prices.shape} "
        f"for {len(bundle.tickers)} tickers."
    )
    logger.info(f"[{market_name}] Local price source summary: {summarize_sources(bundle.source_by_ticker)}")
    return bundle
