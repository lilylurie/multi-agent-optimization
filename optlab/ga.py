# -*- coding: utf-8 -*-
"""Генетический алгоритм с позиционным кодированием (лабораторная 3).

Кодирование -- массив длины N (N владельцев): chrom[i] = номер квартиры,
допустимой для владельца i, или -1 (без квартиры). Порядок владельцев
фиксирован, поэтому разрез хромосомы сопоставим у родителей. Ген берётся
только из предрасчитанного допустимого множества A_i (фильтрация «бесплатно»
гарантирует допустимость по комнатам/дому/этажу).

Операторы: турнирный отбор, элитизм, одноточечный кроссовер по границе,
мутация «переезд» (случайная допустимая квартира). Дубли квартир устраняются
репарацией: конфликтующий владелец переезжает на свободную допустимую ячейку.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from optlab.fitfast import FastFitness
from optlab.greedy import greedy
from optlab.problem import Problem


class GA:
    def __init__(self, prob: Problem, pop: int = 60, iters: int = 150,
                 pm: float = 0.05, pc: float = 0.9, elitism: float = 0.02,
                 tournament: int = 3, memory: int = 0, seed: int = 42,
                 use_memory: bool = False):
        self.prob = prob
        self.pop = pop
        self.iters = iters
        self.pm = pm
        self.pc = pc
        self.tournament = tournament
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.fast = FastFitness(prob)
        self.n = prob.n_owners
        # число лучших особей, сохраняемых без изменений (может быть 0)
        self.n_elite = max(0, int(round(elitism * pop)))
        self.memory = memory          # размер «генетической памяти» (пул лучших)
        self.use_memory = use_memory

        self.order = sorted(range(self.n), key=lambda i: -prob.owners[i].priority)
        # индекс допустимых ячеек для репарации: cell -> индекс в adv[i]
        self.cell_idx = [None] * self.n
        for i in range(self.n):
            self.cell_idx[i] = {int(c): k for k, c in enumerate(prob.admissible[i])}

    # ---- инициализация ---------------------------------------------------
    def _random_chrom(self) -> np.ndarray:
        chrom = np.full(self.n, -1, dtype=int)
        taken = np.zeros(self.prob.n_cells, dtype=bool)
        for i in self.order:
            adv = self.prob.admissible[i]
            free = adv[taken[adv] == False]  # noqa: E712
            if free.size and self.rng.random() < 0.9:
                c = int(self.rng.choice(free))
                chrom[i] = c
                taken[c] = True
        return chrom

    def _greedy_chrom(self) -> np.ndarray:
        return np.asarray(greedy(self.prob, seed=42), dtype=int)

    def init_population(self) -> List[np.ndarray]:
        pop = [self._greedy_chrom()]
        for _ in range(self.pop - 1):
            pop.append(self._random_chrom())
        return pop

    # ---- операторы -------------------------------------------------------
    def _repair(self, chrom: np.ndarray) -> np.ndarray:
        """Устраняет дубли квартир, сохраняя решение допустимым."""
        c = chrom.copy()
        taken = np.zeros(self.prob.n_cells, dtype=bool)
        for i in self.order:
            cell = int(c[i])
            if cell < 0:
                continue
            if taken[cell]:
                # конфликт: переезд на случайную свободную допустимую ячейку
                adv = self.prob.admissible[i]
                free = adv[taken[adv] == False]  # noqa: E712
                c[i] = int(self.rng.choice(free)) if free.size else -1
                if c[i] >= 0:
                    taken[c[i]] = True
            else:
                taken[cell] = True
        return c

    def _crossover(self, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        if self.rng.random() >= self.pc:
            return p1.copy()
        cut = int(self.rng.integers(1, self.n))
        child = np.concatenate([p1[:cut], p2[cut:]])
        return self._repair(child)

    def _mutate(self, chrom: np.ndarray) -> np.ndarray:
        c = chrom.copy()
        for i in range(self.n):
            if self.rng.random() < self.pm:
                adv = self.prob.admissible[i]
                if adv.size:
                    c[i] = int(self.rng.choice(adv))
        return self._repair(c)

    def _tournament(self, fitness: np.ndarray) -> int:
        idx = self.rng.integers(0, self.pop, size=self.tournament)
        return int(idx[np.argmax(fitness[idx])])

    # ---- прогон ----------------------------------------------------------
    def run(self) -> dict:
        pop = self.init_population()
        fit = np.array([self.fast.evaluate(ch)["fitness"] for ch in pop])
        memory_pool: List[np.ndarray] = []

        best_curve = []
        mean_curve = []
        div_curve = []
        best_chrom = pop[int(np.argmax(fit))].copy()
        best_fit = float(np.max(fit))

        for gen in range(self.iters):
            # элитизм
            elite_idx = np.argsort(fit)[-self.n_elite:]
            new_pop = [pop[k].copy() for k in elite_idx]

            # генетическая память: подмешиваем лучшие решения вместо части популяции
            if self.use_memory and memory_pool:
                n_mem = min(len(memory_pool), max(1, self.pop // 10))
                new_pop += [m.copy() for m in memory_pool[:n_mem]]

            while len(new_pop) < self.pop:
                p1 = pop[self._tournament(fit)]
                p2 = pop[self._tournament(fit)]
                child = self._crossover(p1, p2)
                child = self._mutate(child)
                new_pop.append(child)

            pop = new_pop
            fit = np.array([self.fast.evaluate(ch)["fitness"] for ch in pop])

            # обновление памяти лучшими
            if self.use_memory:
                order = np.argsort(fit)[::-1]
                memory_pool = [pop[k].copy() for k in order[:self.memory]]

            gen_best = float(np.max(fit))
            if gen_best > best_fit:
                best_fit = gen_best
                best_chrom = pop[int(np.argmax(fit))].copy()

            best_curve.append(best_fit)
            mean_curve.append(float(np.mean(fit)))
            # разнообразие: средняя попарная доля отличающихся генов
            div = self._diversity(pop)
            div_curve.append(div)

        return {
            "best_chrom": best_chrom,
            "best_fitness": float(best_fit),
            "best_curve": np.asarray(best_curve),
            "mean_curve": np.asarray(mean_curve),
            "diversity_curve": np.asarray(div_curve),
        }

    def _diversity(self, pop: List[np.ndarray]) -> float:
        arr = np.stack(pop)              # (pop, n)
        # доля позиций, по которым индивид отличается от медианы-генотипа
        mode = np.zeros(self.n, dtype=int)
        for j in range(self.n):
            vals = arr[:, j]
            # преобладающий ген (или -1)
            counts = np.bincount(vals[vals >= 0], minlength=self.prob.n_cells)
            if counts.any() and counts.max() > (vals >= 0).sum() / 2:
                mode[j] = int(np.argmax(counts))
            else:
                mode[j] = -1
        diff = (arr != mode).mean()
        return float(diff)


def run_ga_single(prob: Problem, seed: int, **kwargs) -> dict:
    ga = GA(prob, seed=seed, **kwargs)
    return ga.run()