# -*- coding: utf-8 -*-
"""Эксперименты лабораторной 4: роевые алгоритмы.

Часть 1-3: PSO/GWO/ACO (и GSA) на тестовых функциях Sphere, Rastrigin,
Rosenbrock (d=10), 30 прогонов, 10 000 итераций, сводная таблица.
Часть 4: свёрнутая квартирная задача -- PSO оптимизирует множители штрафа
theta=(lambda, s) параметрического жадного решателя.
"""
from __future__ import annotations

import numpy as np

from optlab.experiments import FIGURES_DIR, RESULTS_DIR, save_json, timeit
from optlab.greedy import greedy_folded
from optlab.problem import evaluate
from optlab.swarm import (ACO_continuous, GSA, GWO, PSO, Problem,
                          ALGORITHMS)
from optlab.testfuncs import FUNCTIONS, check_functions

DIM = 10
POP = 30


def run(prob, seed=42, fast=False):
    check_functions()
    iters = 1000 if fast else 10000
    n_runs = 2 if fast else 30
    seeds = list(range(seed, seed + n_runs))
    # GSA дорогой: на полном прогоне число повторов меньше (честно отмечено).
    gsa_runs = 1 if fast else 15

    # Обязательные: PSO, GWO, ACO; GSA -- на «хорошо/отлично».
    algos = {name: ALGORITHMS[name] for name in ["PSO", "GWO", "ACO", "GSA"]}

    results = {}
    for fname, (ff, bounds) in FUNCTIONS.items():
        P = Problem(DIM, bounds[0], bounds[1], ff, fname)
        for aname, cls in algos.items():
            runs = seeds if aname != "GSA" else seeds[:gsa_runs]
            fits, times = [], []
            for s in runs:
                r, dt = timeit(cls(P, pop=POP, iters=iters, seed=s).run)
                fits.append(r["best_f"])
                times.append(dt)
            results[f"{aname}|{fname}"] = {
                "mean": float(np.mean(fits)),
                "median": float(np.median(fits)),
                "std": float(np.std(fits)),
                "dolya_1e-4": float(np.mean([f <= 1e-4 for f in fits])),
                "time_mean": float(np.mean(times)),
                "n_runs": len(runs),
            }

    # ---- Часть 4: свёрнутая квартирная задача -----------------------------
    # theta = (lambda, s): множитель штрафа и масштаб веса статуса. PSO
    # максимизирует качество phi(theta) параметрического жадного решателя.
    # PSO минимизирует -> решаем -phi. Границы по координатам разные.
    box_lb = np.array([0.0, 0.5])
    box_ub = np.array([10.0, 2.0])

    def folded_quality(theta, seed):
        lam, s = theta
        assign = greedy_folded(prob, lam=lam, s=s, seed=int(seed))
        return evaluate(prob, assign, lambda_over=lam, mu=10.0)["fitness"]

    P4 = Problem(2, box_lb, box_ub, lambda x: -folded_quality(x, 1), "folded")
    pso4 = PSO(P4, pop=30, iters=200, seed=seed)
    r4 = pso4.run()
    best_theta = r4["best_x"]

    summary = {
        "dim": DIM, "pop": POP, "iters": iters, "n_runs": n_runs,
        "test_functions": results,
        "folded": {
            "best_theta": best_theta.tolist(),
            "best_quality": folded_quality(best_theta, 1),
            "greedy_baseline": evaluate(
                prob, greedy_folded(prob, lam=3.0, s=1.0, seed=1),
                lambda_over=3.0)["fitness"],
        },
    }
    save_json(summary, "lab4.json")

    # ---- графики ----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for j, fname in enumerate(FUNCTIONS):
        ax = axes[j]
        for aname in algos:
            # рисуем кривую сходимости одного прогона (seed 42) на лог-шкале
            P = Problem(DIM, FUNCTIONS[fname][1][0], FUNCTIONS[fname][1][1],
                        FUNCTIONS[fname][0], fname)
            r = algos[aname](P, pop=POP, iters=iters, seed=42).run()
            h = r["history"]
            x = np.arange(0, len(h), max(1, len(h) // 200))
            ax.plot(x, np.asarray(h)[x], label=aname)
        ax.set_yscale("log")
        ax.set_title(fname)
        ax.set_xlabel("итерация"); ax.set_ylabel("лучший f (log)")
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/lab4_convergence.png", dpi=140)
    plt.close(fig)

    print("ЛР4: тестовые функции (d=10, 30 прогонов)")
    print(f"{'алгоритм':6s} {'функция':10s} {'mean':>10s} {'median':>10s} "
          f"{'std':>8s} {'f<=1e-4':>8s} {'время,с':>8s}")
    for key, r in results.items():
        aname, fname = key.split("|")
        print(f"{aname:6s} {fname:10s} {r['mean']:10.4g} {r['median']:10.4g} "
              f"{r['std']:8.4g} {r['dolya_1e-4']:8.3f} {r['time_mean']:8.2f}")
    print("ЛР4: свёрнутая квартирная задача")
    print(f"  базовый (lam=3, s=1): {summary['folded']['greedy_baseline']:.2f}")
    print(f"  PSO-оптимум theta={np.round(best_theta,3)}: "
          f"quality={summary['folded']['best_quality']:.2f}")
    print("  результаты -> results/lab4.json, figures/lab4_convergence.png")