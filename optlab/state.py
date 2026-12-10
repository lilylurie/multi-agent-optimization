# -*- coding: utf-8 -*-
"""Общее состояние решения и быстрая оценка окрестности.

Решение -- позиционный массив x[i] = номер ячейки или -1 (владелец без
квартиры). Ограничения 1-3 (квартира <= одному владельцу, владелец <= одной
квартиры, допустимость по хотелкам) поддерживаются инвариантом: переход
разрешается только на свободную допустимую ячейку, поэтому повторы не
возникают. Квота института (ограничение 4) допускает нарушение и учитывается
штрафом LAMBDA_OVER -- в духе промежуточных недопустимых состояний методички.
"""
from __future__ import annotations

from typing import List

import numpy as np

from optlab.problem import (LAMBDA_OVER, Problem, evaluate, owner_match)


class SearchState:
    def __init__(self, prob: Problem):
        self.prob = prob
        self.n = prob.n_owners
        self.assign = np.full(self.n, -1, dtype=int)      # владелец -> ячейка
        self.cell_owner = np.full(prob.n_cells, -1, dtype=int)
        self.spent = np.zeros(prob.n_institutes)
        self.inst_of = np.array([prob.owners[i].institute for i in range(self.n)])
        self.quota = np.array([inst.quota_m2 for inst in prob.institutes])
        self.area_by_cell = prob.area_by_cell()

        # Предрасчёт по каждому владельцу: допустимые ячейки, вес*совпадение,
        # площадь.
        self.adv_cells: List[np.ndarray] = []
        self.adv_match: List[np.ndarray] = []
        self.adv_area: List[np.ndarray] = []
        for i in range(self.n):
            cells = np.asarray(prob.admissible[i], dtype=int)
            self.adv_cells.append(cells)
            self.adv_match.append(np.array(
                [prob.owners[i].priority * owner_match(prob, i, int(c)) for c in cells]))
            self.adv_area.append(self.area_by_cell[cells])

    # ------------------------------------------------------------------
    def place(self, i: int, cell: int) -> None:
        """Назначает владельцу i свободную ячейку cell (ячейка свободна)."""
        old = int(self.assign[i])
        if old >= 0:
            self.cell_owner[old] = -1
            self.spent[self.inst_of[i]] -= self.prob.area(old)
        self.assign[i] = cell
        self.cell_owner[cell] = i
        self.spent[self.inst_of[i]] += self.prob.area(cell)

    def vacate(self, i: int) -> None:
        old = int(self.assign[i])
        if old >= 0:
            self.cell_owner[old] = -1
            self.spent[self.inst_of[i]] -= self.prob.area(old)
            self.assign[i] = -1

    def from_array(self, assign: np.ndarray) -> None:
        self.assign = assign.astype(int).copy()
        self.cell_owner[:] = -1
        self.spent[:] = 0.0
        for i in range(self.n):
            c = int(self.assign[i])
            if c >= 0:
                self.cell_owner[c] = i
                self.spent[self.inst_of[i]] += self.prob.area(c)

    # ------------------------------------------------------------------
    def current_match_area(self, i: int):
        """(вклад в score, площадь) текущего назначения владельца i."""
        cur = int(self.assign[i])
        if cur < 0:
            return 0.0, 0.0
        cells = self.adv_cells[i]
        idx = np.where(cells == cur)[0][0]
        return float(self.adv_match[i][idx]), float(self.adv_area[i][idx])

    def neighbor_options(self, i: int):
        """Векторизованный перебор соседей владельца i.

        Возвращает (cells, deltas): варианты перехода и изменение fitness.
        cells содержит ячейки (включая -1 как «освободить»).
        """
        inst = self.inst_of[i]
        cur_match, cur_area = self.current_match_area(i)
        spent = self.spent[inst]
        q = self.quota[inst]
        g0 = max(0.0, spent - q)

        cells = self.adv_cells[i]
        free = self.cell_owner[cells] < 0
        opt_cells = cells[free]
        opt_match = self.adv_match[i][free]
        opt_area = self.adv_area[i][free]

        darea = opt_area - cur_area
        g1 = np.maximum(0.0, spent + darea - q)
        deltas = (opt_match - cur_match) - LAMBDA_OVER * (g1 - g0)

        # вариант «освободить квартиру» (только если владелец сейчас назначен)
        if int(self.assign[i]) >= 0:
            opt_cells = np.concatenate([opt_cells, np.array([-1])])
            dv = (0.0 - cur_match) - LAMBDA_OVER * (max(0.0, spent - cur_area - q) - g0)
            deltas = np.concatenate([deltas, np.array([dv])])
        return opt_cells, deltas

    def best_move(self, i: int):
        """Лучший ход для владельца i: (delta, cell)."""
        cells, deltas = self.neighbor_options(i)
        if cells.size == 0:
            return -np.inf, -1
        k = int(np.argmax(deltas))
        return float(deltas[k]), int(cells[k])

    def free_cells(self, i: int) -> np.ndarray:
        """Допустимые свободные ячейки для владельца i."""
        cells = self.adv_cells[i]
        return cells[self.cell_owner[cells] < 0]

    # ------------------------------------------------------------------
    def total_score(self) -> float:
        """Сумма приоритетов удовлетворённых владельцев (без штрафов)."""
        s = 0.0
        for i in range(self.n):
            c = int(self.assign[i])
            if c >= 0:
                s += self.prob.owners[i].priority * owner_match(self.prob, i, c)
        return s

    def quota_over_total(self) -> float:
        return float(np.sum(np.maximum(0.0, self.spent - self.quota)))

    def fitness(self) -> float:
        return self.total_score() - LAMBDA_OVER * self.quota_over_total()


def random_solution(state: SearchState, rng: np.random.Generator) -> None:
    """Случайная инициализация: каждый владелец занимает случайную свободную
    допустимую ячейку с вероятностью p, иначе остаётся без квартиры."""
    state.assign[:] = -1
    state.cell_owner[:] = -1
    state.spent[:] = 0.0
    order = list(range(state.n))
    rng.shuffle(order)
    for i in order:
        cells = state.free_cells(i)
        if cells.size and rng.random() < 0.9:
            c = int(rng.choice(cells))
            state.place(i, c)


def greedy_solution(state: SearchState, rng: np.random.Generator) -> None:
    """Жадная инициализация (та же базовая линия, что в лаб. 1).

    Берём детерминированный жадный результат с фиксированным seed, чтобы
    метаэвристики стартовали ровно с базовой линии и только улучшали её.
    """
    from optlab.greedy import greedy
    assign = np.asarray(greedy(state.prob, seed=42), dtype=int)
    state.from_array(assign)


def state_to_array(state: SearchState) -> np.ndarray:
    return state.assign.copy()