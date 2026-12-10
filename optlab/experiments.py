# -*- coding: utf-8 -*-
"""Вспомогательные функции для экспериментальных прогонов и сводной статистики."""
from __future__ import annotations

import json
import os
import time
from typing import Callable, Dict, List

import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


def summarize(values: List[float]) -> Dict[str, float]:
    """Сводная статистика серии прогонов (цель -- максимизация качества)."""
    v = np.asarray(values, dtype=float)
    return {
        "mean": float(v.mean()),
        "median": float(np.median(v)),
        "std": float(v.std(ddof=1 if len(v) > 1 else 0)),
        "best": float(v.max()),
        "worst": float(v.min()),
    }


def timeit(fn: Callable, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - t0


def save_json(obj, rel_path: str) -> str:
    path = os.path.join(RESULTS_DIR, rel_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, default=_json_default)
    return path


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(f"Not serializable: {type(o)}")


def make_figures_dir() -> str:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    return FIGURES_DIR