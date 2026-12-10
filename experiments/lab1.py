# -*- coding: utf-8 -*-
"""Эксперименты лабораторной 1: аукцион vs жадный.

Сравниваем жадный, английский и Викри аукционы на N сидах: fitness, число
обслуженных владельцев, перерасход квоты, повторы, время. Сохраняем сводку
и столбчатую диаграмму.
"""
from __future__ import annotations

import numpy as np

from optlab.auction import auction_english, auction_vickrey
from optlab.experiments import (FIGURES_DIR, RESULTS_DIR, save_json, summarize,
                                timeit)
from optlab.greedy import greedy
from optlab.problem import evaluate


def run(prob, seed=42, fast=False):
    n_seeds = 5 if fast else 10
    seeds = list(range(seed, seed + n_seeds))
    methods = {"greedy": greedy, "english": auction_english, "vickrey": auction_vickrey}

    rows = {m: [] for m in methods}
    for s in seeds:
        for m, fn in methods.items():
            result, dt = timeit(fn, prob, seed=s)
            assign = result["assign"] if isinstance(result, dict) else result
            ev = evaluate(prob, assign)
            rows[m].append({
                "seed": s, "fitness": ev["fitness"], "score": ev["score"],
                "served": ev["owners_served"], "satisfied": ev["satisfied"],
                "quota_over": ev["quota_over_m2"], "dups": ev["duplicates"],
                "time": dt,
            })

    summary = {}
    for m in methods:
        vals = rows[m]
        summary[m] = {
            "seeds": n_seeds,
            "fitness": summarize([v["fitness"] for v in vals]),
            "served_mean": float(np.mean([v["served"] for v in vals])),
            "satisfied_mean": float(np.mean([v["satisfied"] for v in vals])),
            "quota_over_mean": float(np.mean([v["quota_over"] for v in vals])),
            "dups_mean": float(np.mean([v["dups"] for v in vals])),
            "time_mean": float(np.mean([v["time"] for v in vals])),
        }
    save_json({"summary": summary, "rows": rows}, "lab1.json")

    # График: средний fitness с разбросом.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(methods)
    means = [summary[m]["fitness"]["mean"] for m in names]
    stds = [summary[m]["fitness"]["std"] for m in names]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(names, means, yerr=stds, capsize=5, color=["#6baed6", "#fd8d3c", "#74c476"])
    ax.set_ylabel("Fitness (max, приоритеты − штраф)")
    ax.set_title("ЛР1: аукцион против жадного (вариант 5, seed 42, 10 прогонов)")
    for x, y in zip(names, means):
        ax.annotate(f"{y:.1f}", (x, y), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{FIGURES_DIR}/lab1_fitness.png", dpi=140)
    plt.close(fig)

    print("ЛР1: сводка по fitness (среднее ± ст.откл.)")
    for m in names:
        f = summary[m]["fitness"]
        print(f"  {m:8s}  {f['mean']:7.1f} ± {f['std']:5.1f}   "
              f"served={summary[m]['served_mean']:.1f}  "
              f"over={summary[m]['quota_over_mean']:.1f} м2  "
              f"t={summary[m]['time_mean']:.2f} с")
    print("  результаты -> results/lab1.json, figures/lab1_fitness.png")