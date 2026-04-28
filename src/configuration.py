from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping

import yaml


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "train.yaml"
DEFAULT_DATASET_DIR = REPO_ROOT / "dataset"
DEFAULT_RESULT_DIR = REPO_ROOT / "result"
DEFAULT_LOG_DIR = REPO_ROOT / "logs"
DEFAULT_RSR_DATA_DIR = Path(
    "/home/silverbullet/develop/project/RSR/Temporal_Relational_Stock_Ranking-master/data"
)
DEFAULT_SP500_RAW_DIR = Path("/home/silverbullet/develop/estimate-main/src/data/US/sp500")
SP500_BASELINE_FALLBACK = DEFAULT_DATASET_DIR / "SP500" / "baseline_data_sp500.npy"

AVAILABLE_MARKETS = ("NASDAQ", "NYSE", "SP500")
AVAILABLE_MODELS = ("Linear", "LSTM", "RSR", "STHAN_SR", "StockMixer")

MARKET_NAME_ALIASES = {
    "NASDAQ": "NASDAQ",
    "NYSE": "NYSE",
    "SP500": "SP500",
    "S&P500": "SP500",
    "SNP500": "SP500",
}

MODEL_NAME_ALIASES = {
    "LINEAR": "Linear",
    "LSTM": "LSTM",
    "RSR": "RSR",
    "STHAN_SR": "STHAN_SR",
    "STHAN": "STHAN_SR",
    "STOCKMIXER": "StockMixer",
}

TRAINER_KEYS = {
    "epochs",
    "steps",
    "learning_rate",
    "alpha",
    "top_k",
    "initial_capital",
    "seed",
}

MODEL_PARAM_KEYS = {
    "Linear": set(),
    "LSTM": {"hidden_dim", "num_layers"},
    "RSR": {"hidden_dim", "dropout"},
    "STHAN_SR": {"hidden_dim"},
    "StockMixer": {"scale"},
}

TOP_LEVEL_CONFIG_KEYS = {"defaults", "markets", "models", "experiments"}


@dataclass(frozen=True)
class MarketConfig:
    name: str
    stock_num: int
    lookback_length: int
    valid_index: int
    test_index: int
    fea_num: int
    market_num: int
    sp500_raw_offset: int = 0


@dataclass(frozen=True)
class TrainerConfig:
    epochs: int
    steps: int
    learning_rate: float
    alpha: float
    top_k: int
    initial_capital: float
    seed: int


@dataclass(frozen=True)
class ExperimentSpec:
    market_name: str
    model_name: str
    market_config: MarketConfig
    trainer: TrainerConfig
    model_params: Dict[str, Any]
    resolved_config: Dict[str, Any]


MARKET_CONFIGS = {
    "NASDAQ": MarketConfig(
        name="NASDAQ",
        stock_num=1026,
        lookback_length=16,
        valid_index=756,
        test_index=1008,
        fea_num=5,
        market_num=20,
    ),
    "NYSE": MarketConfig(
        name="NYSE",
        stock_num=1737,
        lookback_length=16,
        valid_index=756,
        test_index=1008,
        fea_num=5,
        market_num=25,
    ),
    "SP500": MarketConfig(
        name="SP500",
        stock_num=474,
        lookback_length=16,
        valid_index=1006,
        test_index=1259,
        fea_num=5,
        market_num=8,
        sp500_raw_offset=915,
    ),
}


def normalize_market_name(market: str) -> str:
    key = market.upper()
    if key not in MARKET_NAME_ALIASES:
        raise ValueError(f"Unknown market: {market}")
    return MARKET_NAME_ALIASES[key]


def normalize_model_name(model: str) -> str:
    key = model.upper()
    if key not in MODEL_NAME_ALIASES:
        raise ValueError(f"Unknown model: {model}")
    return MODEL_NAME_ALIASES[key]


def normalize_market_names(markets: Iterable[str]) -> List[str]:
    return [normalize_market_name(market) for market in markets]


def normalize_model_names(models: Iterable[str]) -> List[str]:
    return [normalize_model_name(model) for model in models]


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _require_mapping(value: Any, path: str) -> Dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be a mapping, got {type(value)!r}")
    return dict(value)


def _validate_keys(payload: Mapping[str, Any], allowed: set[str], path: str) -> None:
    unknown_keys = sorted(set(payload) - allowed)
    if unknown_keys:
        raise ValueError(f"Unsupported keys in {path}: {unknown_keys}")


def _validate_trainer_block(payload: Mapping[str, Any], path: str) -> Dict[str, Any]:
    block = _require_mapping(payload, path)
    _validate_keys(block, TRAINER_KEYS, path)
    return block


def _validate_model_block(model_name: str, payload: Mapping[str, Any], path: str) -> Dict[str, Any]:
    block = _require_mapping(payload, path)
    allowed_keys = MODEL_PARAM_KEYS[model_name]
    _validate_keys(block, allowed_keys, path)
    return block


def _normalize_market_section(payload: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    normalized: Dict[str, Dict[str, Any]] = {}
    for market_name, section in payload.items():
        canonical_name = normalize_market_name(str(market_name))
        if canonical_name in normalized:
            raise ValueError(f"Duplicate market section after normalization: {market_name}")
        section_mapping = _require_mapping(section, f"markets.{market_name}")
        _validate_keys(section_mapping, {"trainer"}, f"markets.{market_name}")
        normalized[canonical_name] = {
            "trainer": _validate_trainer_block(
                section_mapping.get("trainer", {}),
                f"markets.{market_name}.trainer",
            )
        }
    return normalized


def _normalize_model_section(payload: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    normalized: Dict[str, Dict[str, Any]] = {}
    for model_name, section in payload.items():
        canonical_name = normalize_model_name(str(model_name))
        if canonical_name in normalized:
            raise ValueError(f"Duplicate model section after normalization: {model_name}")
        section_mapping = _require_mapping(section, f"models.{model_name}")
        _validate_keys(section_mapping, {"trainer", "model"}, f"models.{model_name}")
        normalized[canonical_name] = {
            "trainer": _validate_trainer_block(
                section_mapping.get("trainer", {}),
                f"models.{model_name}.trainer",
            ),
            "model": _validate_model_block(
                canonical_name,
                section_mapping.get("model", {}),
                f"models.{model_name}.model",
            ),
        }
    return normalized


def _normalize_experiments_section(
    payload: Mapping[str, Any],
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    normalized: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for market_name, market_section in payload.items():
        canonical_market = normalize_market_name(str(market_name))
        market_mapping = _require_mapping(market_section, f"experiments.{market_name}")
        if canonical_market in normalized:
            raise ValueError(f"Duplicate experiment market after normalization: {market_name}")
        normalized[canonical_market] = {}
        for model_name, experiment_section in market_mapping.items():
            canonical_model = normalize_model_name(str(model_name))
            if canonical_model in normalized[canonical_market]:
                raise ValueError(
                    f"Duplicate experiment section after normalization: {market_name}.{model_name}"
                )
            experiment_mapping = _require_mapping(
                experiment_section,
                f"experiments.{market_name}.{model_name}",
            )
            _validate_keys(
                experiment_mapping,
                {"trainer", "model"},
                f"experiments.{market_name}.{model_name}",
            )
            normalized[canonical_market][canonical_model] = {
                "trainer": _validate_trainer_block(
                    experiment_mapping.get("trainer", {}),
                    f"experiments.{market_name}.{model_name}.trainer",
                ),
                "model": _validate_model_block(
                    canonical_model,
                    experiment_mapping.get("model", {}),
                    f"experiments.{market_name}.{model_name}.model",
                ),
            }
    return normalized


def load_training_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path}")

    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)

    if payload is None:
        payload = {}
    if not isinstance(payload, Mapping):
        raise ValueError(f"Training config must be a mapping, got {type(payload)!r}")

    raw_config = dict(payload)
    _validate_keys(raw_config, TOP_LEVEL_CONFIG_KEYS, str(path))

    defaults = _require_mapping(raw_config.get("defaults", {}), "defaults")
    _validate_keys(defaults, {"trainer"}, "defaults")
    normalized_defaults = {
        "trainer": _validate_trainer_block(defaults.get("trainer", {}), "defaults.trainer")
    }

    markets = _normalize_market_section(_require_mapping(raw_config.get("markets", {}), "markets"))
    models = _normalize_model_section(_require_mapping(raw_config.get("models", {}), "models"))
    experiments = _normalize_experiments_section(
        _require_mapping(raw_config.get("experiments", {}), "experiments")
    )

    return {
        "defaults": normalized_defaults,
        "markets": markets,
        "models": models,
        "experiments": experiments,
    }


def _trainer_config_from_payload(payload: Mapping[str, Any]) -> TrainerConfig:
    required_keys = sorted(TRAINER_KEYS - set(payload))
    if required_keys:
        raise ValueError(f"Resolved trainer config is missing required keys: {required_keys}")

    trainer = TrainerConfig(
        epochs=int(payload["epochs"]),
        steps=int(payload["steps"]),
        learning_rate=float(payload["learning_rate"]),
        alpha=float(payload["alpha"]),
        top_k=int(payload["top_k"]),
        initial_capital=float(payload["initial_capital"]),
        seed=int(payload["seed"]),
    )

    if trainer.epochs <= 0:
        raise ValueError("epochs must be > 0")
    if trainer.steps <= 0:
        raise ValueError("steps must be > 0")
    if trainer.learning_rate <= 0:
        raise ValueError("learning_rate must be > 0")
    if trainer.alpha < 0:
        raise ValueError("alpha must be >= 0")
    if trainer.top_k <= 0:
        raise ValueError("top_k must be > 0")
    if trainer.initial_capital <= 0:
        raise ValueError("initial_capital must be > 0")

    return trainer


def cli_trainer_overrides(args: Any) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    for field_name in TRAINER_KEYS:
        value = getattr(args, field_name, None)
        if value is not None:
            overrides[field_name] = value
    return {"trainer": overrides} if overrides else {}


def resolve_experiment_spec(
    config_payload: Mapping[str, Any],
    market_name: str,
    model_name: str,
    args: Any,
) -> ExperimentSpec:
    merged_payload: Dict[str, Any] = {}
    merged_payload = deep_merge(merged_payload, config_payload.get("defaults", {}))
    merged_payload = deep_merge(merged_payload, config_payload.get("markets", {}).get(market_name, {}))
    merged_payload = deep_merge(merged_payload, config_payload.get("models", {}).get(model_name, {}))
    merged_payload = deep_merge(
        merged_payload,
        config_payload.get("experiments", {}).get(market_name, {}).get(model_name, {}),
    )
    merged_payload = deep_merge(merged_payload, cli_trainer_overrides(args))

    trainer_payload = _validate_trainer_block(merged_payload.get("trainer", {}), "resolved.trainer")
    model_payload = _validate_model_block(
        model_name,
        merged_payload.get("model", {}),
        "resolved.model",
    )
    trainer = _trainer_config_from_payload(trainer_payload)
    market_config = MARKET_CONFIGS[market_name]

    resolved_config = {
        "trainer": {
            "epochs": trainer.epochs,
            "steps": trainer.steps,
            "learning_rate": trainer.learning_rate,
            "alpha": trainer.alpha,
            "top_k": trainer.top_k,
            "initial_capital": trainer.initial_capital,
            "seed": trainer.seed,
        },
        "model": dict(model_payload),
    }

    return ExperimentSpec(
        market_name=market_name,
        model_name=model_name,
        market_config=market_config,
        trainer=trainer,
        model_params=dict(model_payload),
        resolved_config=resolved_config,
    )
