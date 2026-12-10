# -*- coding: utf-8 -*-
"""Жадный алгоритм с приоритетами (базовая линия, лабораторная 1).

Сортировка владельцев по убыванию веса статуса, затем по числу доступных
ячеек (самый ограниченный -- первым). Для каждого владельца выбираем лучшую
по совпадению хотелок допустимую свободную квартиру, не нарушающую квоту
института. Решение остаётся допустимым по квотам и повторам.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from optlab.problem import Problem, owner_match


def greedy(prob: Problem, seed: int = 42) -> List[Optional[int]]:
    """Возвращает назначение assign[i] = ячейка или -1 (владелец без квартиры)."""
    rng = np.random.default_rng(seed)
    n = prob.n_owners
    # Сортировка: (вес убыв., число доступных ячеек возр., случайный порядок).
    order = sorted(
        range(n),
        key=lambda i: (-prob.owners[i].priority, len(prob.admissible[i]),
                       rng.random()),
    )
    assign = [-1] * n
    taken = np.zeros(prob.n_cells, dtype=bool)
    spent = np.zeros(prob.n_institutes, dtype=float)

    for i in order:
        inst = prob.owners[i].institute
        quota = prob.institutes[inst].quota_m2
        best_cell = -1
        best_match = -1.0
        for cell in prob.admissible[i]:
            if taken[cell]:
                continue
            # Квартира не должна вывести институт за квоту.
            if spent[inst] + prob.area(cell) > quota + 1e-9:
                continue
            m = owner_match(prob, i, cell)
            if m > best_match:
                best_match = m
                best_cell = cell
        if best_cell >= 0:
            assign[i] = best_cell
            taken[best_cell] = True
            spent[inst] += prob.area(best_cell)
    return assign


def greedy_scaled(prob: Problem, s: float = 1.0, seed: int = 42):
    """Жадный, параметризованный масштабом веса статуса s.

    Используется свёрнутой задачей лаб. 4: масштаб s меняет приоритет владельца
    при сортировке и выборе квартиры, а оценка качества выполняется отдельно
    с множителями штрафов (см. evaluate).
    """
    rng = np.random.default_rng(seed)
    n = prob.n_owners
    order = sorted(
        range(n),
        key=lambda i: (-s * prob.owners[i].priority, len(prob.admissible[i]),
                       rng.random()),
    )
    assign = [-1] * n
    taken = np.zeros(prob.n_cells, dtype=bool)
    spent = np.zeros(prob.n_institutes, dtype=float)
    for i in order:
        inst = prob.owners[i].institute
        quota = prob.institutes[inst].quota_m2
        best_cell, best_match = -1, -np.inf
        for cell in prob.admissible[i]:
            if taken[cell]:
                continue
            if spent[inst] + prob.area(cell) > quota + 1e-9:
                continue
            m = s * prob.owners[i].priority * owner_match(prob, i, cell)
            if m > best_match:
                best_match, best_cell = m, cell
        if best_cell >= 0:
            assign[i] = best_cell
            taken[best_cell] = True
            spent[inst] += prob.area(best_cell)
    return assign


def greedy_folded(prob: Problem, lam: float = 3.0, s: float = 1.0, seed: int = 42):
    """Параметрический жадный для свёрнутой задачи лаб. 4.

    В отличие от базового жадного, разрешает выход за квоту, если «ценность»
    квартиры перевешивает штраф lam за перерасход. Множитель lam и масштаб s
    веса статуса -- оптимизируемые параметры theta. Качество оценивается через
    evaluate(..., lambda_over=lam), что замыкает свёртку.
    """
    rng = np.random.default_rng(seed)
    n = prob.n_owners
    order = sorted(
        range(n),
        key=lambda i: (-s * prob.owners[i].priority, len(prob.admissible[i]),
                       rng.random()),
    )
    assign = [-1] * n
    taken = np.zeros(prob.n_cells, dtype=bool)
    spent = np.zeros(prob.n_institutes, dtype=float)
    for i in order:
        inst = prob.owners[i].institute
        q = prob.institutes[inst].quota_m2
        best_cell, best_val = -1, -np.inf
        for cell in prob.admissible[i]:
            if taken[cell]:
                continue
            val = (s * prob.owners[i].priority * owner_match(prob, i, cell)
                   - lam * max(0.0, spent[inst] + prob.area(cell) - q))
            if val > best_val:
                best_val, best_cell = val, cell
        if best_cell >= 0 and best_val > 0:
            assign[i] = best_cell
            taken[best_cell] = True
            spent[inst] += prob.area(best_cell)
    return assign