# -*- coding: utf-8 -*-
"""Быстрый (векторизованный) расчёт целевой функции для популяций ГА.

На вход -- позиционная хромосома assign[i] = ячейка или -1. Все владельцы
кодируются по фиксированному порядку (по убыванию статуса). Предрасчётные
матрицы (владелец x ячейка): вес*совпадение и площадь -- позволяют считать
фитнес целой хромосомы за один проход numpy.
"""
from __future__ import annotations

import numpy as np

from optlab.problem import LAMBDA_OVER, MU_VIOL, Problem, owner_match


class FastFitness:
    def __init__(self, prob: Problem):
        self.prob = prob
        self.n = prob.n_owners
        self.nc = prob.n_cells
        self.n_inst = prob.n_institutes
        self.inst_of = np.array([prob.owners[i].institute for i in range(self.n)])
        self.quota = np.array([inst.quota_m2 for inst in prob.institutes])
        # Матрицы (n_owners, n_cells): вклад в score и площадь.
        self.match = np.zeros((self.n, self.nc))
        self.area = np.zeros((self.n, self.nc))
        for i in range(self.n):
            for c in prob.admissible[i]:
                self.match[i, c] = prob.owners[i].priority * owner_match(prob, i, int(c))
                self.area[i, c] = prob.apartments_by_cell[int(c)].area

    def evaluate(self, assign) -> dict:
        a = np.asarray(assign, dtype=int)
        valid = a >= 0
        idx = np.arange(self.n)
        score = float(np.sum(np.where(valid, self.match[idx, np.where(valid, a, 0)], 0.0)))
        areas = np.where(valid, self.area[idx, np.where(valid, a, 0)], 0.0)
        spent = np.bincount(self.inst_of[valid], weights=areas[valid],
                            minlength=self.n_inst)
        quota_over = float(np.sum(np.maximum(0.0, spent - self.quota)))
        cell_taken = np.bincount(a[valid], minlength=self.nc)
        dups = int(np.sum(cell_taken > 1))
        fitness = score - LAMBDA_OVER * quota_over - MU_VIOL * dups
        return {"score": score, "fitness": float(fitness),
                "quota_over": quota_over, "dups": dups,
                "served": int(np.sum(valid))}