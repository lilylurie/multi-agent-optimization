# -*- coding: utf-8 -*-
"""Гиперэвристика и мультиагентный конвейер (лабораторная 6).

UCB-арбитр выбирает между пятью эвристиками-«агентами» (операторами), каждый
из которых делает один шаг над текущим решением. Награда агента -- прирост
fitness за шаг. Формула UCB балансирует «исследование» (ещё не пробованный
агент) и «использование» (известно хороший агент):

    i = argmax( score_i + C * sqrt(2 ln(total) / pulls_i) )

Бюджет -- число оценок целевой функции (шагов). Сравнивается с лучшим
одиночным методом при том же бюджете.
"""
from __future__ import annotations

import numpy as np

from optlab.problem import Problem
from optlab.state import SearchState, greedy_solution

OPS = ["greedy", "tabu", "anneal", "local", "mutate"]


class HyperArbiter:
    def __init__(self, prob: Problem, seed: int = 42, budget: int = 20000,
                 C: float = 1.0):
        self.prob = prob
        self.seed = seed
        self.budget = budget
        self.C = C
        self.rng = np.random.default_rng(seed)
        self.state = SearchState(prob)
        greedy_solution(self.state, self.rng)
        self.scores = np.zeros(len(OPS))
        self.pulls = np.zeros(len(OPS))
        self.total = 0
        self.tabu = []          # список табу для оператора tabu
        self.tabu_set = set()
        self.T = 10.0           # температура для оператора anneal
        self.op_trace = []

    # ---- операторы: один шаг, возвращают прирост fitness -----------------
    def _op_greedy(self) -> float:
        best_i, best_cell, best_d = -1, -1, 0.0
        for i in range(self.state.n):
            cells, deltas = self.state.neighbor_options(i)
            if cells.size == 0:
                continue
            j = int(np.argmax(deltas))
            if deltas[j] > best_d:
                best_d, best_i, best_cell = float(deltas[j]), i, int(cells[j])
        if best_i < 0:
            return 0.0
        self._apply(best_i, best_cell)
        return best_d

    def _op_tabu(self) -> float:
        best_i, best_cell, best_d = -1, -1, -np.inf
        for i in range(self.state.n):
            cells, deltas = self.state.neighbor_options(i)
            if cells.size == 0:
                continue
            # не-табу ходы
            allowed = np.array([
                (i, int(c)) not in self.tabu_set for c in cells])
            if not allowed.any():
                continue
            j = int(np.argmax(np.where(allowed, deltas, -np.inf)))
            if deltas[j] > best_d:
                best_d, best_i, best_cell = float(deltas[j]), i, int(cells[j])
        if best_i < 0:
            return 0.0
        self._apply(best_i, best_cell)
        self.tabu.append((best_i, best_cell))
        self.tabu_set.add((best_i, best_cell))
        if len(self.tabu) > 15:
            self.tabu_set.discard(self.tabu.pop(0))
        return best_d

    def _op_anneal(self) -> float:
        i = int(self.rng.integers(0, self.state.n))
        cells, deltas = self.state.neighbor_options(i)
        if cells.size == 0:
            return 0.0
        j = int(self.rng.integers(0, len(cells)))
        d = float(deltas[j])
        if d >= 0 or self.rng.random() < np.exp(d / self.T):
            self._apply(i, int(cells[j]))
            self.T *= 0.999
        return d if d > 0 else 0.0

    def _op_local(self) -> float:
        for i in range(self.state.n):
            cells, deltas = self.state.neighbor_options(i)
            if cells.size == 0:
                continue
            j = int(np.argmax(deltas))
            if deltas[j] > 1e-12:
                self._apply(i, int(cells[j]))
                return float(deltas[j])
        return 0.0

    def _op_mutate(self) -> float:
        i = int(self.rng.integers(0, self.state.n))
        cells, deltas = self.state.neighbor_options(i)
        if cells.size == 0:
            return 0.0
        j = int(self.rng.integers(0, len(cells)))
        before = self.state.fitness()
        self._apply(i, int(cells[j]))
        return self.state.fitness() - before

    def _apply(self, i: int, cell: int) -> None:
        if cell >= 0:
            self.state.place(i, cell)
        else:
            self.state.vacate(i)

    OPS_FN = {"greedy": _op_greedy, "tabu": _op_tabu, "anneal": _op_anneal,
              "local": _op_local, "mutate": _op_mutate}

    # ---- запуск -----------------------------------------------------------
    def run(self) -> dict:
        best_f = self.state.fitness()
        best_assign = self.state.assign.copy()
        history = [best_f]
        picks = np.zeros(len(OPS))

        for step in range(1, self.budget + 1):
            # UCB-выбор
            if self.total == 0:
                i = int(self.rng.integers(0, len(OPS)))
            else:
                ucb = (self.scores / np.maximum(self.pulls, 1e-9)
                       + self.C * np.sqrt(2 * np.log(self.total) / np.maximum(self.pulls, 1e-9)))
                i = int(np.argmax(ucb))
            gain = self.OPS_FN[OPS[i]](self)
            self.scores[i] += gain
            self.pulls[i] += 1
            self.total += 1
            picks[i] += 1
            f = self.state.fitness()
            if f > best_f:
                best_f = f
                best_assign = self.state.assign.copy()
            history.append(best_f)

        return {"best_assign": best_assign, "best_fitness": float(best_f),
                "history": np.asarray(history), "picks": picks.tolist(),
                "scores": self.scores.tolist(), "pulls": self.pulls.tolist()}


def best_single(prob: Problem, seed: int = 42, budget: int = 20000) -> dict:
    """Лучший одиночный метод: жадный спуск (best improvement) на том же
    бюджете шагов. Используется для сравнения с гиперэвристикой."""
    from optlab.local_search import best_improvement
    from optlab.state import SearchState, greedy_solution
    rng = np.random.default_rng(seed)
    st = SearchState(prob)
    greedy_solution(st, rng)
    return best_improvement(prob, st.assign, max_iters=budget)