# -*- coding: utf-8 -*-
"""Локальный поиск в гибридных подходах (лабораторная 5).

Три механизма спуска по окрестности «переезд владельца на другую допустимую
квартиру» (или освобождение):
  * жадный (best improvement) -- полный перебор соседей и шаг к лучшему;
  * стохастический -- случайный сосед, принятие, если лучше;
  * первый лучший (first improvement) -- первый улучшающий сосед.

Применяются к решению, полученному другим методом (лаб. 2/3), а также
встраиваются в середину (каждые N шагов) -- меметическая схема.
"""
from __future__ import annotations

import numpy as np

from optlab.problem import Problem
from optlab.state import SearchState, greedy_solution


def _to_state(prob: Problem, assign) -> SearchState:
    st = SearchState(prob)
    import numpy as _np
    st.from_array(_np.asarray(assign, dtype=int))
    return st


def best_improvement(prob: Problem, assign, max_iters: int = 5000) -> dict:
    """Жадный спуск: на каждом шаге -- лучший улучшающий ход среди всех владельцев."""
    st = _to_state(prob, assign)
    best_f = st.fitness()
    best_assign = st.assign.copy()
    improvements = 0
    for _ in range(max_iters):
        best_i, best_cell, best_delta = -1, -1, 0.0
        for i in range(st.n):
            cells, deltas = st.neighbor_options(i)
            if cells.size == 0:
                continue
            j = int(np.argmax(deltas))
            if deltas[j] > best_delta:
                best_delta = float(deltas[j])
                best_i, best_cell = i, int(cells[j])
        if best_i < 0 or best_delta <= 1e-12:
            break
        if best_cell >= 0:
            st.place(best_i, best_cell)
        else:
            st.vacate(best_i)
        f = st.fitness()
        if f > best_f:
            best_f, best_assign = f, st.assign.copy()
            improvements += 1
    return {"best_assign": best_assign, "best_fitness": float(best_f),
            "improvements": improvements, "iters_done": improvements + 1}


def first_improvement(prob: Problem, assign, max_iters: int = 5000) -> dict:
    """Первый лучший: перебор владельцев, шаг к первому улучшающему соседу."""
    st = _to_state(prob, assign)
    best_f = st.fitness()
    best_assign = st.assign.copy()
    improvements = 0
    for _ in range(max_iters):
        moved = False
        for i in range(st.n):
            cells, deltas = st.neighbor_options(i)
            if cells.size == 0:
                continue
            j = int(np.argmax(deltas))
            if deltas[j] > 1e-12:
                c = int(cells[j])
                st.place(i, c) if c >= 0 else st.vacate(i)
                f = st.fitness()
                if f > best_f:
                    best_f, best_assign = f, st.assign.copy()
                improvements += 1
                moved = True
                break
        if not moved:
            break
    return {"best_assign": best_assign, "best_fitness": float(best_f),
            "improvements": improvements, "iters_done": improvements + 1}


def stochastic_descent(prob: Problem, assign, max_iters: int = 20000,
                       seed: int = 42) -> dict:
    """Стохастический спуск: случайный сосед, принятие, если лучше."""
    rng = np.random.default_rng(seed)
    st = _to_state(prob, assign)
    best_f = st.fitness()
    best_assign = st.assign.copy()
    improvements = 0
    no_gain = 0
    for _ in range(max_iters):
        i = int(rng.integers(0, st.n))
        cells, deltas = st.neighbor_options(i)
        if cells.size == 0:
            continue
        j = int(rng.integers(0, len(cells)))
        if deltas[j] > 1e-12:
            c = int(cells[j])
            st.place(i, c) if c >= 0 else st.vacate(i)
            f = st.fitness()
            if f > best_f:
                best_f, best_assign = f, st.assign.copy()
            improvements += 1
            no_gain = 0
        else:
            no_gain += 1
        if no_gain > 2000:
            break
    return {"best_assign": best_assign, "best_fitness": float(best_f),
            "improvements": improvements, "iters_done": improvements + 1}


def memetic(prob: Problem, seed: int = 42, period: int = 100,
            method: str = "first", base_iters: int = 2000) -> dict:
    """Меметическая схема: локальное уточнение каждые `period` шагов основного
    поиска (случайное улучшение с жадным стартом между уточнениями).
    Возвращает итоговое решение и историю."""
    rng = np.random.default_rng(seed)
    st = SearchState(prob)
    greedy_solution(st, rng)
    history = [st.fitness()]
    for step in range(base_iters):
        # простой случайный шаг как «глобальный» движок
        i = int(rng.integers(0, st.n))
        cells, deltas = st.neighbor_options(i)
        if cells.size:
            j = int(np.argmax(deltas))
            if deltas[j] >= 0:
                c = int(cells[j])
                st.place(i, c) if c >= 0 else st.vacate(i)
        if (step + 1) % period == 0:
            sub = best_improvement(prob, st.assign, max_iters=period)
            st.from_array(sub["best_assign"])
        history.append(st.fitness())
    return {"best_assign": st.assign.copy(), "best_fitness": st.fitness(),
            "history": np.asarray(history)}