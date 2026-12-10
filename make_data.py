# -*- coding: utf-8 -*-
"""Генерация детерминированного набора данных варианта.

Использование:
    python make_data.py --config configs/var5.yaml --seed 42 \
        --out data/var5.json

Два запуска с одним seed дают битово одинаковые данные (проверка -- sha256).
"""
from __future__ import annotations

import argparse
import hashlib

import numpy as np
import yaml

from optlab.data_io import save_problem
from optlab.problem import build_problem


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/var5.json")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if "seed" in config:
        config["seed"] = args.seed

    rng = np.random.default_rng(args.seed)
    prob = build_problem(rng, config)
    save_problem(prob, args.out)
    print(f"Записано: {args.out}")
    print(f"sha256: {sha256(args.out)}")


if __name__ == "__main__":
    main()