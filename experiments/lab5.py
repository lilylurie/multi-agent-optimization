# -*- coding: utf-8 -*-
"""Эксперименты лабораторной 5: локальный поиск в гибридах.

Сравниваем жадный, стохастический и первый-лучший спуски, применённые к
базовому (жадному) решению, а также варианты встраивания: только в конце,
меметическая схема (каждые N шагов).
"""
from __future__ import annotations

import numpy as np

from optlab.experiments import FIGURES_DIR, RESULTS_DIR, save_json, timeit
from optlab.greedy import greedy
from optlab.local_search import (best_improvement, first_improvement,
                                 memetic, stochastic_descent)
from optlab.problem import evaluate
from optlab.state import SearchState, random_solution


def run(prob, seed=42, fast=False):
    base = greedy(prob, 42)
    base_ev = evaluate(prob, base)
    n_seeds = 2 if fast else 5
    seeds = list(range(seed, seed + n_seeds))

    methods = {
        "best_improvement": best_improvement,
        "first_improvement": first_improvement,
        "stochastic": stochastic_descent,
    }
    rows = {}
    for name, fn in methods.items():
        fits, imps, times, worsened = [], [], [], 0
        for s in seeds:
            kwargs = {"seed": s} if name == "stochastic" else {}
            res, dt = timeit(fn, prob, base, **kwargs)
            fits.append(res["best_fitness"])
            imps.append(res["improvements"])
            times.append(dt)
            if res["best_fitness"] < base_ev["fitness"] - 1e-9:
                worsened += 1
        rows[name] = {
            "fitness_mean": float(np.mean(fits)),
            "fitness_std": float(np.std(fits)),
            "improvements_mean": float(np.mean(imps)),
            "time_mean": float(np.mean(times)),
            "worsened_share": worsened / len(seeds),
            "start_fitness": base_ev["fitness"],
        }

    # встраивание: только в конце vs меметическая схема
    end_only = best_improvement(prob, base, max_iters=20000)
    mem = memetic(prob, seed=seed, period=100, base_iters=2000, method="first")

    # спуски из случайного старта (демонстрация самих механизмов)
    random_desc = {}
    for name, fn in methods.items():
        st = SearchState(prob)
        rng = np.random.default_rng(seed + 2)
        random_solution(st, rng)
        start = st.fitness()
        kwargs = {"seed": seed + 3} if name == "stochastic" else {}
        res, _ = timeit(fn, prob, st.assign, **kwargs)
        random_desc[name] = {"start": start, "finish": res["best_fitness"],
                             "gain": res["best_fitness"] - start}

    summary = {
        "n_seeds": n_seeds,
        "base_fitness": base_ev["fitness"],
        "descents": rows,
        "random_start_descents": random_desc,
        "embedding": {
            "no_refinement": base_ev["fitness"],
            "only_at_end": end_only["best_fitness"],
            "memetic_every100": mem["best_fitness"],
        },
    }
    save_json(summary, "lab5.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(mem["history"], label="меметическая схема (уточнение каждые 100 шагов)")
    ax.axhline(base_ev["fitness"], ls="--", color="gray", label="базовая линия (жадный)")
    ax.set_xlabel("шаг"); ax.set_ylabel("fitness (best-so-far)")
    ax.set_title("ЛР5: локальное уточнение в ходе поиска")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/lab5_memetic.png", dpi=140)
    plt.close(fig)

    print("ЛР5: спуски из базового (жадного) решения")
    print(f"  базовая линия fitness = {base_ev['fitness']:.2f}")
    for name, r in rows.items():
        print(f"  {name:18s} {r['fitness_mean']:6.2f} ± {r['fitness_std']:4.2f}  "
              f"улучш.={r['improvements_mean']:.0f}  t={r['time_mean']:.2f} с  "
              f"ухудш.={r['worsened_share']:.2f}")
    print("ЛР5: спуски из случайного старта (демонстрация механизма)")
    for name, r in random_desc.items():
        print(f"  {name:18s} старт={r['start']:6.1f} -> финиш={r['finish']:6.1f} "
              f"(прирост {r['gain']:+.1f})")
    print("ЛР5: встраивание")
    for k, v in summary["embedding"].items():
        print(f"  {k:20s} {v:.2f}")
    print("  результаты -> results/lab5.json, figures/lab5_memetic.png")