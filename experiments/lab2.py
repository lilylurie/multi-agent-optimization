# -*- coding: utf-8 -*-
"""Эксперименты лабораторной 2: tabu search и имитация отжига.

Параметрический перебор на усечённом фонде (методичка §9.4):
  * tabu: длина списка k в {5,10,20}, 10 000 итераций;
  * отжиг: T0 в {10,100,1000} (alpha=0.95) и alpha в {0.90,0.95,0.99} (T0=100).

Затем финальные прогоны выбранных конфигураций на полном фонде для §9.
"""
from __future__ import annotations

import numpy as np

from optlab.experiments import (FIGURES_DIR, RESULTS_DIR, save_json, summarize,
                                timeit)
from optlab.metaheur import simulated_annealing, tabu_search
from optlab.problem import evaluate
from optlab.truncate import truncated_problem

BUILDINGS = [0, 1, 3]   # 2 обычных + 1 элитный подъезд
N_TRUNC = 120           # владельцев на усечённом фонде


def _run_repeats(fn, prob, seeds, **kwargs):
    fits, times, histories = [], [], []
    for s in seeds:
        res, dt = timeit(fn, prob, seed=s, **kwargs)
        fits.append(res["best_fitness"])
        times.append(dt)
        histories.append(res["history"])
    return fits, times, histories


def _mean_curve(histories, iters):
    """Усреднённая кривая лучшего результата по прогонам (прореживание)."""
    out = []
    for h in histories:
        # приводим к общему числу точек
        arr = h[:iters + 1]
        out.append(arr)
    m = min(len(x) for x in out)
    return np.mean([x[:m] for x in out], axis=0)


def run(prob, seed=42, fast=False):
    n_seeds = 3 if fast else 10
    iters = 2000 if fast else 10000
    seeds = list(range(seed, seed + n_seeds))

    trunc = truncated_problem(prob, BUILDINGS, N_TRUNC)
    print(f"Усечённый фонд: {trunc.n_cells} квартир, {trunc.n_owners} владельцев")

    # ---- tabu: параметрический перебор -----------------------------------
    tabu_sweep = {}
    for k in [5, 10, 20]:
        fits, times, hist = _run_repeats(tabu_search, trunc, seeds, k=k, iters=iters)
        tabu_sweep[f"k={k}"] = {
            "fitness": summarize(fits), "time_mean": float(np.mean(times)),
            "curve": _mean_curve(hist, iters).tolist(),
        }

    # ---- отжиг: параметрический перебор ----------------------------------
    anneal_cfg = []
    for T0 in [10, 100, 1000]:
        anneal_cfg.append((T0, 0.95))
    for alpha in [0.90, 0.95, 0.99]:
        anneal_cfg.append((100, alpha))
    # убираем дубликат (100, 0.95)
    anneal_cfg = list(dict.fromkeys(anneal_cfg))

    anneal_sweep = {}
    for (T0, alpha) in anneal_cfg:
        fits, times, hist = _run_repeats(simulated_annealing, trunc, seeds,
                                         T0=T0, alpha=alpha, iters=iters)
        anneal_sweep[f"T0={T0},a={alpha}"] = {
            "fitness": summarize(fits), "time_mean": float(np.mean(times)),
            "curve": _mean_curve(hist, iters).tolist(),
        }

    # ---- выбор лучшей конфигурации по среднему ----------------------------
    best_k = max(tabu_sweep, key=lambda k: tabu_sweep[k]["fitness"]["mean"])
    best_anneal = max(anneal_sweep, key=lambda k: anneal_sweep[k]["fitness"]["mean"])
    k_val = int(best_k.split("=")[1])
    _p0, _pa = best_anneal.split(",")
    T0_val = float(_p0.split("=")[1])
    alpha_val = float(_pa.split("=")[1])

    # ---- финальные прогоны на полном фонде --------------------------------
    full_tabu_fits, full_tabu_times, _ = _run_repeats(
        tabu_search, prob, seeds, k=k_val, iters=iters)
    full_anneal_fits, full_anneal_times, _ = _run_repeats(
        simulated_annealing, prob, seeds, T0=T0_val, alpha=alpha_val, iters=iters)
    full_anneal_cfg = best_anneal

    summary = {
        "truncated": {"buildings": BUILDINGS, "n_owners": N_TRUNC},
        "tabu_sweep": tabu_sweep,
        "anneal_sweep": anneal_sweep,
        "best_k": best_k,
        "best_anneal": best_anneal,
        "full_data": {
            "tabu": {"fitness": summarize(full_tabu_fits),
                     "time_mean": float(np.mean(full_tabu_times)), "k": k_val},
            "anneal": {"fitness": summarize(full_anneal_fits),
                       "time_mean": float(np.mean(full_anneal_times)),
                       "cfg": full_anneal_cfg},
        },
        "iters": iters, "n_seeds": n_seeds,
    }
    save_json(summary, "lab2.json")

    # ---- графики сходимости (усечённый фонд) ------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for label, data in tabu_sweep.items():
        axes[0].plot(np.arange(len(data["curve"])), data["curve"], label=label)
    axes[0].set_xlabel("итерация"); axes[0].set_ylabel("лучший fitness (best-so-far)")
    axes[0].set_title("Tabu search: влияние длины списка k")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    for label, data in anneal_sweep.items():
        axes[1].plot(np.arange(len(data["curve"])), data["curve"], label=label)
    axes[1].set_xlabel("итерация"); axes[1].set_ylabel("лучший fitness (best-so-far)")
    axes[1].set_title("Имитация отжига: влияние T0 и alpha")
    axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/lab2_convergence.png", dpi=140)
    plt.close(fig)

    # сравнение двух методов на усечённом фонде
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(np.arange(len(tabu_sweep[best_k]["curve"])), tabu_sweep[best_k]["curve"],
            label=f"tabu (k={k_val})", color="#d62728")
    ax.plot(np.arange(len(anneal_sweep[best_anneal]["curve"])),
            anneal_sweep[best_anneal]["curve"], label=f"отжиг ({best_anneal})", color="#1f77b4")
    ax.set_xlabel("итерация"); ax.set_ylabel("лучший fitness (best-so-far)")
    ax.set_title("ЛР2: tabu против отжига (усреднено по прогонам)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/lab2_compare.png", dpi=140)
    plt.close(fig)

    print("ЛР2: tabu (усечённый фонд, средний fitness)")
    for label, d in tabu_sweep.items():
        f = d["fitness"]; print(f"  {label:6s}  {f['mean']:6.1f} ± {f['std']:4.1f}")
    print("ЛР2: отжиг (усечённый фонд, средний fitness)")
    for label, d in anneal_sweep.items():
        f = d["fitness"]; print(f"  {label:14s}  {f['mean']:6.1f} ± {f['std']:4.1f}")
    print(f"Лучшие: tabu {best_k}, отжиг {best_anneal}")
    print("ЛР2: полный фонд")
    fd = summary["full_data"]
    ft = fd["tabu"]["fitness"]; fa = fd["anneal"]["fitness"]
    print(f"  tabu   {ft['mean']:6.1f} ± {ft['std']:4.1f}  t={fd['tabu']['time_mean']:.1f} с")
    print(f"  отжиг  {fa['mean']:6.1f} ± {fa['std']:4.1f}  t={fd['anneal']['time_mean']:.1f} с")
    print("  результаты -> results/lab2.json, figures/lab2_*.png")