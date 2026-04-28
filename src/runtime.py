from __future__ import annotations

import json
import random
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch


class ExperimentLogger:
    def __init__(self, path: Path):
        self.path = path
        self.handle = None

    def __enter__(self) -> "ExperimentLogger":
        ensure_dir(self.path.parent)
        self.handle = self.path.open("w", encoding="utf-8")
        return self

    def __exit__(self, exc_type, exc, exc_tb) -> None:
        if self.handle is not None:
            self.handle.close()
            self.handle = None

    def info(self, message: str = "") -> None:
        print(message)
        if self.handle is not None:
            self.handle.write(f"{message}\n")
            self.handle.flush()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: Optional[str]) -> torch.device:
    if device_name:
        return torch.device(device_name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, pd.DatetimeIndex):
        return [item.isoformat() for item in value]
    raise TypeError(f"Object of type {type(value)!r} is not JSON serializable")


def to_builtin_types(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_builtin_types(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_builtin_types(item) for item in value]
    if isinstance(value, tuple):
        return [to_builtin_types(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, pd.DatetimeIndex):
        return [item.isoformat() for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=json_default)


def fatal_exit(context: str, exc: Exception) -> None:
    print(f"FATAL: {context}")
    traceback.print_exception(type(exc), exc, exc.__traceback__)
    raise SystemExit(0)
