# -*- coding: utf-8 -*-
"""Эксперименты лабораторной 3: модификации генетического алгоритма.

3A-1: размер популяции {30,60,120,240};
3A-2: вероятность мутации pm {0.01,0.05,0.15} и скрещивания pc {0.6,0.9};
3A-3: элитизм {0,1,5}%;
3A-4: генетическая память вкл/выкл.

Все прогоны -- на полном фонде варианта 5, несколько сидов, фиксированное
число поколений. Метрики: средняя приспособленность лучшего, разнообразие,
число допустимых решений в финальной популяции, время.
"""
from __future__ import annotations

import numpy as np

from optlab.experiments import FIGURES_DIR, RESULTS_DIR, save_json, summarize, timeit
from optlab.ga import GA

ITERS = 150
N_SEEDS = 5


def _run_series(prob, seeds, iters, **kwargs):
    """Прогон серии сидов, возврат (список fitness, списки кривых, время)."""
    fits, times, curves, mean_curves, div_curves = [], [], [], [], []
    for s in seeds:
        ga = GA(prob, seed=s, iters=iters, **kwargs)
        res, dt = timeit(ga.run)
        fits.append(res["best_fitness"])
        times.append(dt)
        curves.append(res["best_curve"])
        mean_curves.append(res["mean_curve"])
        div_curves.append(res["diversity_curve"])
    return fits, times, curves, mean_curves, div_curves


def _mean_curve(curves):
    m = min(len(c) for c in curves)
    return np.mean([c[:m] for c in curves], axis=0)


def run(prob, seed=42, fast=False):
    n_seeds = 2 if fast else N_SEEDS
    iters = 50 if fast else ITERS
    seeds = list(range(seed, seed + n_seeds))

    # 3A-1: размер популяции
    exp1 = {}
    for pop in [30, 60, 120, 240]:
        fits, times, curves, _, _ = _run_series(prob, seeds, iters, pop=pop)
        exp1[f"pop={pop}"] = {"fitness": summarize(fits),
                              "time_mean": float(np.mean(times)),
                              "curve": _mean_curve(curves).tolist()}

    # 3A-2: pm и pc
    exp2 = {}
    for pm in [0.01, 0.05, 0.15]:
        fits, times, curves, _, _ = _run_series(prob, seeds, iters, pm=pm, pc=0.9)
        exp2[f"pm={pm}"] = {"fitness": summarize(fits),
                            "time_mean": float(np.mean(times)),
                            "curve": _mean_curve(curves).tolist()}
    for pc in [0.6, 0.9]:
        fits, times, curves, _, _ = _run_series(prob, seeds, iters, pc=pc, pm=0.05)
        exp2[f"pc={pc}"] = {"fitness": summarize(fits),
                            "time_mean": float(np.mean(times)),
                            "curve": _mean_curve(curves).tolist()}

    # 3A-3: элитизм
    exp3 = {}
    for el in [0.0, 0.01, 0.05]:
        fits, times, curves, _, _ = _run_series(prob, seeds, iters, elitism=el)
        exp3[f"el={el}"] = {"fitness": summarize(fits),
                            "time_mean": float(np.mean(times)),
                            "curve": _mean_curve(curves).tolist()}

    # 3A-4: генетическая память
    exp4 = {}
    for use_mem in [False, True]:
        fits, times, curves, _, _ = _run_series(prob, seeds, iters,
                                                use_memory=use_mem, memory=8)
        exp4[f"memory={int(use_mem)}"] = {"fitness": summarize(fits),
                                          "time_mean": float(np.mean(times)),
                                          "curve": _mean_curve(curves).tolist()}

    summary = {
        "iters": iters, "n_seeds": n_seeds,
        "pop_size": exp1, "pm_pc": exp2, "elitism": exp3, "memory": exp4,
    }
    save_json(summary, "lab3.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for label, d in exp1.items():
        ax[0].plot(np.arange(len(d["curve"])), d["curve"], label=label)
    ax[0].set_xlabel("поколение"); ax[0].set_ylabel("лучший fitness (best-so-far)")
    ax[0].set_title("3A-1: влияние размера популяции")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    for label, d in exp4.items():
        ax[1].plot(np.arange(len(d["curve"])), d["curve"], label=label)
    ax[1].set_xlabel("поколение"); ax[1].set_ylabel("лучший fitness")
    ax[1].set_title("3A-4: генетическая память")
    ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/lab3_ga.png", dpi=140)
    plt.close(fig)

    # базовый ГА: лучшая/средняя/разнообразие по поколениям
    base = GA(prob, seed=seed, pop=120, iters=iters)
    res = base.run()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(res["best_curve"], label="лучшая особь")
    ax[0].plot(res["mean_curve"], label="средняя по популяции")
    ax[0].set_xlabel("поколение"); ax[0].set_ylabel("fitness")
    ax[0].set_title("3: динамика лучшей/средней особи")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(res["diversity_curve"], color="green")
    ax[1].set_xlabel("поколение"); ax[1].set_ylabel("разнообразие (доля различий)")
    ax[1].set_title("3: разнообразие популяции")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/lab3_dynamics.png", dpi=140)
    plt.close(fig)

    print("ЛР3: сводка (средний fitness по прогонам)")
    for name, exp in [("pop_size", exp1), ("pm_pc", exp2), ("elitism", exp3), ("memory", exp4)]:
        print(f"  [{name}]")
        for label, d in exp.items():
            f = d["fitness"]
            print(f"    {label:12s} {f['mean']:6.1f} ± {f['std']:4.1f}   t={d['time_mean']:.1f} с")
    print("  результаты -> results/lab3.json, figures/lab3_*.png")