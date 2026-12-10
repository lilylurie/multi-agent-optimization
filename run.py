# -*- coding: utf-8 -*-
"""Точка входа сквозного курса.

Запуск:
    python -m run --lab N --seed 42 --config configs/var5.yaml

Каждая лабораторная запускает свои эксперименты, кладёт результаты в results/
и рисунки в figures/.
"""
from __future__ import annotations

import argparse

import yaml

from optlab.data_io import load_problem

DATA = "data/var5.json"
CONFIG = "configs/var5.yaml"


def load():
    with open(CONFIG, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    prob = load_problem(DATA)
    return prob, config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lab", type=int, required=True, choices=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--fast", action="store_true",
                    help="сокращённые прогоны для быстрой проверки")
    args = ap.parse_args()

    prob, config = load()

    if args.lab == 1:
        from experiments.lab1 import run
        run(prob, args.seed, fast=args.fast)
    elif args.lab == 2:
        from experiments.lab2 import run
        run(prob, args.seed, fast=args.fast)
    elif args.lab == 3:
        from experiments.lab3 import run
        run(prob, args.seed, fast=args.fast)
    elif args.lab == 4:
        from experiments.lab4 import run
        run(prob, args.seed, fast=args.fast)
    elif args.lab == 5:
        from experiments.lab5 import run
        run(prob, args.seed, fast=args.fast)
    elif args.lab == 6:
        from experiments.lab6 import run
        run(prob, args.seed, fast=args.fast)


if __name__ == "__main__":
    main()