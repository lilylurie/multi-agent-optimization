# -*- coding: utf-8 -*-
"""Поиск с запретами (tabu search), лабораторная 2.

Окрестность -- «переставить одного владельца на другую допустимую квартиру»
(или освободить). На каждой итерации перебираются все владельцы, выбирается
лучший не-табу ход; недавние ходы помещаются в список табу длины k. Критерий
аспирации разрешает запрещённый ход, если он улучшает глобальный лучший
результат.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from optlab.problem import Problem
from optlab.state import SearchState, greedy_solution, random_solution


def tabu_search(prob: Problem, seed: int = 42, k: int = 10, iters: int = 10000,
                init: str = "greedy") -> dict:
    rng = np.random.default_rng(seed)
    state = SearchState(prob)
    if init == "greedy":
        greedy_solution(state, rng)
    else:
        random_solution(state, rng)

    best_fit = state.fitness()
    best_assign = state.assign.copy()

    # Список табу: пары (владелец, ячейка), запрещённые на ближайшие k ходов.
    tabu: List[Tuple[int, int]] = []
    tabu_set = set()

    history = [best_fit]

    for _ in range(iters):
        order = list(range(state.n))
        rng.shuffle(order)
        best_delta = -np.inf
        best_i = -1
        best_cell = -1
        for i in order:
            cells, deltas = state.neighbor_options(i)
            if cells.size == 0:
                continue
            # Исключаем табу-ходы, кроме аспирации (улучшение глобального best).
            allowed = np.ones(len(cells), dtype=bool)
            for idx, c in enumerate(cells.tolist()):
                if (i, int(c)) in tabu_set:
                    # аспирация: разрешить, если текущая дельта даёт новый best
                    if best_fit + deltas[idx] > best_fit + 1e-12:
                        allowed[idx] = True
                    else:
                        allowed[idx] = False
            if not allowed.any():
                continue
            j = int(np.argmax(np.where(allowed, deltas, -np.inf)))
            if deltas[j] > best_delta:
                best_delta = float(deltas[j])
                best_i = i
                best_cell = int(cells[j])

        if best_i < 0:
            break  # нет допустимых ходов

        # применяем ход
        if best_cell >= 0:
            state.place(best_i, best_cell)
        else:
            state.vacate(best_i)

        # добавляем в табу (запоминаем сам ход), ограничиваем длину
        tabu.append((best_i, best_cell))
        tabu_set.add((best_i, best_cell))
        if len(tabu) > k:
            removed = tabu.pop(0)
            tabu_set.discard(removed)

        f = state.fitness()
        if f > best_fit:
            best_fit = f
            best_assign = state.assign.copy()
        history.append(best_fit)

    return {"best_assign": best_assign, "best_fitness": float(best_fit),
            "history": np.asarray(history, dtype=float)}


def simulated_annealing(prob: Problem, seed: int = 42, T0: float = 100.0,
                        alpha: float = 0.95, iters: int = 10000,
                        Tmin: float = 1e-3, init: str = "greedy") -> dict:
    """Имитация отжига с геометрическим расписанием T_{t+1} = alpha*T_t."""
    rng = np.random.default_rng(seed)
    state = SearchState(prob)
    if init == "greedy":
        greedy_solution(state, rng)
    else:
        random_solution(state, rng)

    best_fit = state.fitness()
    best_assign = state.assign.copy()
    T = T0
    history = [best_fit]

    for _ in range(iters):
        i = int(rng.integers(0, state.n))
        cells, deltas = state.neighbor_options(i)
        if cells.size == 0:
            continue
        j = int(rng.integers(0, len(cells)))
        d = float(deltas[j])
        if d >= 0 or rng.random() < np.exp(d / T):
            c = int(cells[j])
            if c >= 0:
                state.place(i, c)
            else:
                state.vacate(i)
            f = state.fitness()
            if f > best_fit:
                best_fit = f
                best_assign = state.assign.copy()
        T *= alpha
        history.append(best_fit)

    return {"best_assign": best_assign, "best_fitness": float(best_fit),
            "history": np.asarray(history, dtype=float)}