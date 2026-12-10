# -*- coding: utf-8 -*-
"""Эксперименты лабораторной 6: гиперэвристика (UCB-арбитр).

Сравниваем UCB-гиперэвристику с лучшим одиночным методом при том же бюджете
оценок целевой функции, показываем выбор эвристик по ходу решения и рост f.
"""
from __future__ import annotations

import numpy as np

from optlab.experiments import FIGURES_DIR, RESULTS_DIR, save_json, timeit
from optlab.hyper import HyperArbiter, OPS, best_single


def run(prob, seed=42, fast=False):
    budget = 2000 if fast else 20000
    n_seeds = 2 if fast else 5
    seeds = list(range(seed, seed + n_seeds))

    hyper_fits, hyper_picks = [], []
    for s in seeds:
        ha = HyperArbiter(prob, seed=s, budget=budget)
        res, dt = timeit(ha.run)
        hyper_fits.append(res["best_fitness"])
        hyper_picks.append(res["picks"])
    single_fits = []
    for s in seeds:
        res, dt = timeit(best_single, prob, seed=s, budget=budget)
        single_fits.append(res["best_fitness"])

    # подробный прогон для графиков
    ha = HyperArbiter(prob, seed=seed, budget=budget)
    full = ha.run()
    single = best_single(prob, seed=seed, budget=budget)

    summary = {
        "budget": budget, "n_seeds": n_seeds,
        "hyper": {"mean": float(np.mean(hyper_fits)),
                  "std": float(np.std(hyper_fits))},
        "best_single": {"mean": float(np.mean(single_fits)),
                        "std": float(np.std(single_fits))},
        "picks": np.mean(np.asarray(hyper_picks), axis=0).tolist(),
        "detail": {
            "hyper_final": full["best_fitness"],
            "single_final": single["best_fitness"],
            "picks": full["picks"],
        },
    }
    save_json(summary, "lab6.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    # график выбора: доля каждого оператора по ходу решения
    history = full["history"]
    # накопительная доля выбранных операторов
    sel = np.array(full["picks"], dtype=float)
    total = sel.sum()
    axes[0].bar(range(len(OPS)), sel / total, color="#8c6bb1")
    axes[0].set_xticks(range(len(OPS))); axes[0].set_xticklabels(OPS)
    axes[0].set_ylabel("доля выбранных шагов")
    axes[0].set_title("ЛР6: какие эвристики выбрал UCB-арбитр")
    axes[0].grid(alpha=0.3, axis="y")
    axes[1].plot(history, label="гиперэвристика (UCB)", color="#3182bd")
    axes[1].axhline(single["best_fitness"], ls="--", color="gray",
                    label=f"лучший одиночный ({single['best_fitness']:.1f})")
    axes[1].set_xlabel("шаг"); axes[1].set_ylabel("лучший fitness")
    axes[1].set_title("ЛР6: рост f гиперэвристики против лучшего одиночного")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/lab6_hyper.png", dpi=140)
    plt.close(fig)

    print("ЛР6: гиперэвристика против лучшего одиночного метода")
    h = summary["hyper"]; s = summary["best_single"]
    print(f"  гиперэвристика (UCB): {h['mean']:.2f} ± {h['std']:.2f}")
    print(f"  лучший одиночный:     {s['mean']:.2f} ± {s['std']:.2f}")
    print(f"  выбор операторов (доли): {np.round(summary['picks'],2).tolist()}")
    print("  результаты -> results/lab6.json, figures/lab6_hyper.png")