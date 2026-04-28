from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from backtest import plot_model_backtest, run_backtest
from configuration import ExperimentSpec, MarketConfig
from data_pipeline import (
    PriceBundle,
    RelationInputs,
    TrainingData,
    get_batch,
    load_relation_inputs,
    summarize_sources,
)
from evaluator import evaluate
from model_factory import build_model, forward_model
from models.stockmixer import get_loss
from runtime import ExperimentLogger, ensure_dir, set_seeds, to_builtin_types, write_json


def evaluate_split(
    model_name: str,
    model: torch.nn.Module,
    data: TrainingData,
    config: MarketConfig,
    steps: int,
    alpha: float,
    device: torch.device,
    relation_inputs: RelationInputs,
    start_index: int,
    end_index: int,
    return_detail: bool = False,
) -> Dict[str, Any]:
    length = end_index - start_index
    if length <= 0:
        raise ValueError(
            f"Invalid evaluation range for {config.name}: start_index={start_index}, end_index={end_index}"
        )

    predictions = np.zeros((config.stock_num, length), dtype=np.float32)
    ground_truth = np.zeros((config.stock_num, length), dtype=np.float32)
    masks = np.zeros((config.stock_num, length), dtype=np.float32)

    total_loss = 0.0
    total_reg_loss = 0.0
    total_rank_loss = 0.0
    offset_start = start_index - config.lookback_length - steps + 1
    offset_end = end_index - config.lookback_length - steps + 1
    if offset_start < 0 or offset_end <= offset_start:
        raise ValueError(
            f"Evaluation offsets are invalid for {config.name}: [{offset_start}, {offset_end})"
        )

    model.eval()
    with torch.no_grad():
        for column_index, offset in enumerate(range(offset_start, offset_end)):
            batch = [
                torch.as_tensor(array, dtype=torch.float32, device=device)
                for array in get_batch(data, config, steps, offset)
            ]
            data_batch, mask_batch, price_batch, gt_batch = batch
            prediction = forward_model(model_name, model, data_batch, relation_inputs)
            cur_loss, cur_reg_loss, cur_rank_loss, return_ratio = get_loss(
                prediction,
                gt_batch,
                price_batch,
                mask_batch,
                config.stock_num,
                alpha,
            )
            total_loss += float(cur_loss.item())
            total_reg_loss += float(cur_reg_loss.item())
            total_rank_loss += float(cur_rank_loss.item())

            predictions[:, column_index] = return_ratio[:, 0].detach().cpu().numpy()
            ground_truth[:, column_index] = gt_batch[:, 0].detach().cpu().numpy()
            masks[:, column_index] = mask_batch[:, 0].detach().cpu().numpy()

    metrics = evaluate(predictions, ground_truth, masks)
    payload: Dict[str, Any] = {
        "loss": total_loss / length,
        "reg_loss": total_reg_loss / length,
        "rank_loss": total_rank_loss / length,
        "metrics": metrics,
    }
    if return_detail:
        payload.update(
            {
                "pred_return": predictions,
                "ground_truth": ground_truth,
                "mask": masks,
                "target_indices": np.arange(start_index, end_index, dtype=np.int64),
            }
        )
    return payload


def train_one_epoch(
    model_name: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    data: TrainingData,
    config: MarketConfig,
    steps: int,
    alpha: float,
    device: torch.device,
    relation_inputs: RelationInputs,
) -> Dict[str, float]:
    offsets = np.arange(0, config.valid_index - config.lookback_length - steps + 1, dtype=int)
    if len(offsets) == 0:
        raise ValueError(
            f"No training offsets are available for {config.name} with steps={steps} "
            f"and lookback_length={config.lookback_length}"
        )
    np.random.shuffle(offsets)

    total_loss = 0.0
    total_reg_loss = 0.0
    total_rank_loss = 0.0
    model.train()

    for offset in offsets:
        batch = [
            torch.as_tensor(array, dtype=torch.float32, device=device)
            for array in get_batch(data, config, steps, offset)
        ]
        data_batch, mask_batch, price_batch, gt_batch = batch
        optimizer.zero_grad()
        prediction = forward_model(model_name, model, data_batch, relation_inputs)
        loss, reg_loss, rank_loss, _ = get_loss(
            prediction,
            gt_batch,
            price_batch,
            mask_batch,
            config.stock_num,
            alpha,
        )
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        total_reg_loss += float(reg_loss.item())
        total_rank_loss += float(rank_loss.item())

    divisor = float(len(offsets))
    return {
        "loss": total_loss / divisor,
        "reg_loss": total_reg_loss / divisor,
        "rank_loss": total_rank_loss / divisor,
    }


def clone_state_dict(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    cloned: Dict[str, Any] = {}
    for name, value in state_dict.items():
        if torch.is_tensor(value):
            cloned[name] = value.detach().cpu().clone()
        else:
            cloned[name] = copy.deepcopy(value)
    return cloned


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    spec: ExperimentSpec,
    best_valid: Dict[str, Any],
) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "model_name": spec.model_name,
        "market_name": spec.market_name,
        "market_config": to_builtin_types(asdict(spec.market_config)),
        "resolved_config": to_builtin_types(spec.resolved_config),
        "best_valid": to_builtin_types(best_valid),
    }
    ensure_dir(path.parent)
    torch.save(payload, path)


def plot_training_history(
    path: Path,
    history_df: pd.DataFrame,
    model_name: str,
    market_name: str,
) -> None:
    if history_df.empty:
        return

    ensure_dir(path.parent)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    epoch_values = history_df["epoch"].to_numpy()

    axes[0, 0].plot(epoch_values, history_df["train_loss"], label="Train")
    axes[0, 0].plot(epoch_values, history_df["valid_loss"], label="Valid")
    axes[0, 0].plot(epoch_values, history_df["test_loss"], label="Test")
    axes[0, 0].set_title("Loss")
    axes[0, 0].grid(True)
    axes[0, 0].legend()

    axes[0, 1].plot(epoch_values, history_df["valid_ic"], label="Valid IC")
    axes[0, 1].plot(epoch_values, history_df["test_ic"], label="Test IC")
    axes[0, 1].set_title("IC")
    axes[0, 1].grid(True)
    axes[0, 1].legend()

    axes[1, 0].plot(epoch_values, history_df["valid_sharpe5"], label="Valid sharpe5")
    axes[1, 0].plot(epoch_values, history_df["test_sharpe5"], label="Test sharpe5")
    axes[1, 0].set_title("Sharpe5")
    axes[1, 0].grid(True)
    axes[1, 0].legend()

    axes[1, 1].plot(epoch_values, history_df["valid_prec_10"], label="Valid prec@10")
    axes[1, 1].plot(epoch_values, history_df["test_prec_10"], label="Test prec@10")
    axes[1, 1].set_title("Precision@10")
    axes[1, 1].grid(True)
    axes[1, 1].legend()

    fig.suptitle(f"{model_name} on {market_name}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_model_experiment(
    spec: ExperimentSpec,
    training_data: TrainingData,
    price_bundle: PriceBundle,
    benchmark_df: pd.DataFrame,
    dataset_dir: Path,
    result_dir: Path,
    log_dir: Path,
    relation_name: str,
    device: torch.device,
) -> Dict[str, Any]:
    experiment_result_dir = result_dir / spec.model_name / spec.market_name
    log_path = log_dir / spec.model_name / spec.market_name / "train.log"
    checkpoint_path = experiment_result_dir / "best_model.pt"

    ensure_dir(experiment_result_dir)
    history_rows: List[Dict[str, Any]] = []
    best_valid_loss = float("inf")
    best_valid_snapshot: Optional[Dict[str, Any]] = None
    best_state_dict: Optional[Dict[str, Any]] = None

    with ExperimentLogger(log_path) as logger:
        logger.info("=" * 60)
        logger.info(f"Market: {spec.market_name}")
        logger.info(f"Model: {spec.model_name}")
        logger.info(f"Device: {device}")
        logger.info(f"Training shape: {training_data.eod_data.shape}")
        logger.info(f"Resolved config: {spec.resolved_config}")
        logger.info(f"Real price source summary: {summarize_sources(price_bundle.source_by_ticker)}")

        set_seeds(spec.trainer.seed)
        relation_inputs = load_relation_inputs(
            model_name=spec.model_name,
            market_name=spec.market_name,
            config=spec.market_config,
            dataset_dir=dataset_dir,
            relation_name=relation_name,
            device=device,
        )
        model = build_model(
            spec.model_name,
            spec.market_config,
            relation_inputs,
            device,
            spec.model_params,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=spec.trainer.learning_rate)

        for epoch in range(1, spec.trainer.epochs + 1):
            train_stats = train_one_epoch(
                model_name=spec.model_name,
                model=model,
                optimizer=optimizer,
                data=training_data,
                config=spec.market_config,
                steps=spec.trainer.steps,
                alpha=spec.trainer.alpha,
                device=device,
                relation_inputs=relation_inputs,
            )
            valid_stats = evaluate_split(
                model_name=spec.model_name,
                model=model,
                data=training_data,
                config=spec.market_config,
                steps=spec.trainer.steps,
                alpha=spec.trainer.alpha,
                device=device,
                relation_inputs=relation_inputs,
                start_index=spec.market_config.valid_index,
                end_index=spec.market_config.test_index,
            )
            test_stats = evaluate_split(
                model_name=spec.model_name,
                model=model,
                data=training_data,
                config=spec.market_config,
                steps=spec.trainer.steps,
                alpha=spec.trainer.alpha,
                device=device,
                relation_inputs=relation_inputs,
                start_index=spec.market_config.test_index,
                end_index=training_data.trade_dates,
            )

            history_row = {
                "epoch": epoch,
                "train_loss": train_stats["loss"],
                "train_reg_loss": train_stats["reg_loss"],
                "train_rank_loss": train_stats["rank_loss"],
                "valid_loss": valid_stats["loss"],
                "valid_reg_loss": valid_stats["reg_loss"],
                "valid_rank_loss": valid_stats["rank_loss"],
                "test_loss": test_stats["loss"],
                "test_reg_loss": test_stats["reg_loss"],
                "test_rank_loss": test_stats["rank_loss"],
                "valid_ic": valid_stats["metrics"]["IC"],
                "valid_prec_10": valid_stats["metrics"]["prec_10"],
                "valid_sharpe5": valid_stats["metrics"]["sharpe5"],
                "test_ic": test_stats["metrics"]["IC"],
                "test_prec_10": test_stats["metrics"]["prec_10"],
                "test_sharpe5": test_stats["metrics"]["sharpe5"],
            }
            history_rows.append(history_row)

            logger.info(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_stats['loss']:.6f} "
                f"valid_loss={valid_stats['loss']:.6f} "
                f"test_loss={test_stats['loss']:.6f} "
                f"valid_IC={valid_stats['metrics']['IC']:.4f} "
                f"test_IC={test_stats['metrics']['IC']:.4f}"
            )

            if valid_stats["loss"] < best_valid_loss:
                best_valid_loss = valid_stats["loss"]
                best_valid_snapshot = {
                    "epoch": epoch,
                    "valid_loss": valid_stats["loss"],
                    "valid_metrics": valid_stats["metrics"],
                    "test_loss": test_stats["loss"],
                    "test_metrics": test_stats["metrics"],
                }
                best_state_dict = clone_state_dict(model.state_dict())
                save_checkpoint(
                    checkpoint_path,
                    model=model,
                    spec=spec,
                    best_valid=best_valid_snapshot,
                )
                logger.info(f"Checkpoint updated: {checkpoint_path}")

        if best_valid_snapshot is None or best_state_dict is None:
            raise RuntimeError(
                f"{spec.model_name} on {spec.market_name} did not record any validation metric."
            )

        history_df = pd.DataFrame(history_rows)
        history_df.to_csv(experiment_result_dir / "train_metrics.csv", index=False)
        write_json(
            experiment_result_dir / "train_metrics.json",
            {
                "market": spec.market_name,
                "model": spec.model_name,
                "resolved_config": spec.resolved_config,
                "history": history_rows,
                "best_valid": best_valid_snapshot,
            },
        )
        plot_training_history(
            experiment_result_dir / "training_history.png",
            history_df,
            model_name=spec.model_name,
            market_name=spec.market_name,
        )

        model.load_state_dict(best_state_dict)
        logger.info(f"Loaded best checkpoint from memory from epoch {best_valid_snapshot['epoch']}.")

        test_detail = evaluate_split(
            model_name=spec.model_name,
            model=model,
            data=training_data,
            config=spec.market_config,
            steps=spec.trainer.steps,
            alpha=spec.trainer.alpha,
            device=device,
            relation_inputs=relation_inputs,
            start_index=spec.market_config.test_index,
            end_index=training_data.trade_dates,
            return_detail=True,
        )

        backtest_df = run_backtest(
            pred_return=test_detail["pred_return"],
            pred_mask=test_detail["mask"],
            price_bundle=price_bundle,
            start_index=spec.market_config.test_index,
            steps=spec.trainer.steps,
            top_k=spec.trainer.top_k,
            initial_capital=spec.trainer.initial_capital,
        )
        backtest_df.to_csv(experiment_result_dir / "daily_backtest.csv", index=False)

        backtest_metrics = {
            "market": spec.market_name,
            "model": spec.model_name,
            "resolved_config": spec.resolved_config,
            "final_capital": float(backtest_df["capital"].iloc[-1]),
            "profit_usd": float(backtest_df["profit_usd"].iloc[-1]),
            "cumulative_return": float(
                backtest_df["capital"].iloc[-1] / spec.trainer.initial_capital - 1.0
            ),
            "num_test_days": int(len(backtest_df)),
            "num_skipped_days": int((backtest_df["selected_count"] == 0).sum()),
            "best_checkpoint": str(checkpoint_path),
            "best_valid_epoch": int(best_valid_snapshot["epoch"]),
            "price_source_summary": summarize_sources(price_bundle.source_by_ticker),
        }
        write_json(experiment_result_dir / "backtest_metrics.json", backtest_metrics)
        plot_model_backtest(
            experiment_result_dir / "backtest_curve.png",
            backtest_df=backtest_df,
            benchmark_df=benchmark_df,
            market_name=spec.market_name,
            model_name=spec.model_name,
            initial_capital=spec.trainer.initial_capital,
        )

        logger.info(
            f"Backtest finished | final_capital={backtest_metrics['final_capital']:.2f} "
            f"profit={backtest_metrics['profit_usd']:.2f} "
            f"return={backtest_metrics['cumulative_return']:.4%}"
        )

    return {
        "summary": backtest_metrics,
        "curve": backtest_df,
    }
