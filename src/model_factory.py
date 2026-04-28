from __future__ import annotations

from typing import Any, Dict

import torch

from configuration import MarketConfig
from data_pipeline import RelationInputs
from models.linear import Linear
from models.lstm import LSTM
from models.rsr import RSR
from models.stockmixer import StockMixer


def build_model(
    model_name: str,
    config: MarketConfig,
    relation_inputs: RelationInputs,
    device: torch.device,
    model_params: Dict[str, Any],
) -> torch.nn.Module:
    if model_name == "StockMixer":
        model = StockMixer(
            stocks=config.stock_num,
            time_steps=config.lookback_length,
            channels=config.fea_num,
            market=config.market_num,
            scale=int(model_params.get("scale", 3)),
        )
    elif model_name == "Linear":
        model = Linear(config.lookback_length, config.fea_num)
    elif model_name == "LSTM":
        model = LSTM(
            input_dim=config.fea_num,
            hidden_dim=int(model_params.get("hidden_dim", 64)),
            num_layers=int(model_params.get("num_layers", 2)),
        )
    elif model_name == "RSR":
        if relation_inputs.relation_tensor is None:
            raise ValueError("RSR requires relation_tensor to be loaded.")
        relation_dim = relation_inputs.relation_tensor.shape[2]
        model = RSR(
            num_stocks=config.stock_num,
            input_dim=config.fea_num,
            hidden_dim=int(model_params.get("hidden_dim", 64)),
            relation_dim=relation_dim,
            dropout=float(model_params.get("dropout", 0.0)),
        )
        model.set_relation_data(relation_inputs.relation_tensor)
    elif model_name == "STHAN_SR":
        try:
            from models.sthan import STHAN_SR
        except ImportError as exc:
            raise ImportError("STHAN_SR requires torch_geometric to be installed.") from exc
        model = STHAN_SR(
            num_stocks=config.stock_num,
            fea_dim=config.fea_num,
            hidden_dim=int(model_params.get("hidden_dim", 32)),
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model.to(device)


def forward_model(
    model_name: str,
    model: torch.nn.Module,
    data_batch: torch.Tensor,
    relation_inputs: RelationInputs,
) -> torch.Tensor:
    if model_name == "STHAN_SR":
        if relation_inputs.hyp_input is None:
            raise ValueError("STHAN_SR requires hyp_input to be loaded.")
        return model(data_batch, relation_inputs.hyp_input).view(data_batch.shape[0], 1)
    return model(data_batch)
