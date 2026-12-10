# -*- coding: utf-8 -*-
"""Роевые алгоритмы многомерной оптимизации (лабораторная 4).

Единый интерфейс (разд. 11.4):
    Problem(dim, lb, ub, f, name)  -- задача
    Swarm.run() -> dict(best_x, best_f, history)

Реализованы PSO, GWO и упрощённый непрерывный ACO (обязательные) и GSA
(на «хорошо/отлично»). Используются только numpy -- без готовых библиотек
метаэвристик.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Problem:
    dim: int
    lb: float
    ub: float
    f: object
    name: str


class PSO:
    """Частицы: v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x).
    w линейно убывает от 0.9 до 0.4, c1=c2=2.0, vmax=0.2*(ub-lb).
    """
    def __init__(self, problem, pop=30, iters=10000, seed=42):
        self.problem = problem
        self.pop = pop
        self.iters = iters
        self.rng = np.random.default_rng(seed)

    def run(self):
        p = self.problem
        lb, ub = p.lb, p.ub
        rng = self.rng
        x = rng.uniform(lb, ub, (self.pop, p.dim))
        v = rng.uniform(-(ub - lb) * 0.1, (ub - lb) * 0.1, (self.pop, p.dim))
        pbest = x.copy()
        pbest_f = np.array([p.f(xi) for xi in x])
        g = int(np.argmin(pbest_f))
        gbest = pbest[g].copy()
        gbest_f = pbest_f[g]
        vmax = 0.2 * (ub - lb)
        c1 = c2 = 2.0
        w0, w1 = 0.9, 0.4
        history = [gbest_f]
        for it in range(self.iters):
            w = w0 - (w0 - w1) * it / max(1, self.iters - 1)
            r1 = rng.random((self.pop, p.dim))
            r2 = rng.random((self.pop, p.dim))
            v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
            v = np.clip(v, -vmax, vmax)
            x = x + v
            x = np.clip(x, lb, ub)
            f = np.array([p.f(xi) for xi in x])
            better = f < pbest_f
            pbest[better] = x[better]
            pbest_f[better] = f[better]
            gi = int(np.argmin(pbest_f))
            if pbest_f[gi] < gbest_f:
                gbest_f = pbest_f[gi]
                gbest = pbest[gi].copy()
            history.append(gbest_f)
        return {"best_x": gbest, "best_f": float(gbest_f),
                "history": np.asarray(history)}


class GWO:
    """Серый волк: три лидера alpha, beta, delta; a убывает 2->0."""
    def __init__(self, problem, pop=30, iters=10000, seed=42):
        self.problem = problem
        self.pop = pop
        self.iters = iters
        self.rng = np.random.default_rng(seed)

    def run(self):
        p = self.problem
        lb, ub = p.lb, p.ub
        rng = self.rng
        x = rng.uniform(lb, ub, (self.pop, p.dim))
        f = np.array([p.f(xi) for xi in x])
        order = np.argsort(f)
        alpha, beta, delta = x[order[0]].copy(), x[order[1]].copy(), x[order[2]].copy()
        af, bf, df = f[order[0]], f[order[1]], f[order[2]]
        history = [float(af)]
        for it in range(self.iters):
            a = 2.0 - 2.0 * it / max(1, self.iters - 1)
            for i in range(self.pop):
                r1 = rng.random(p.dim); r2 = rng.random(p.dim)
                A1 = 2 * a * r1 - a; C1 = 2 * r2
                D_alpha = np.abs(C1 * alpha - x[i])
                X1 = alpha - A1 * D_alpha
                r1 = rng.random(p.dim); r2 = rng.random(p.dim)
                A2 = 2 * a * r1 - a; C2 = 2 * r2
                D_beta = np.abs(C2 * beta - x[i])
                X2 = beta - A2 * D_beta
                r1 = rng.random(p.dim); r2 = rng.random(p.dim)
                A3 = 2 * a * r1 - a; C3 = 2 * r2
                D_delta = np.abs(C3 * delta - x[i])
                X3 = delta - A3 * D_delta
                x[i] = np.clip((X1 + X2 + X3) / 3.0, lb, ub)
            f = np.array([p.f(xi) for xi in x])
            order = np.argsort(f)
            if f[order[0]] < af:
                alpha, af = x[order[0]].copy(), f[order[0]]
            if f[order[1]] < bf:
                beta, bf = x[order[1]].copy(), f[order[1]]
            if f[order[2]] < df:
                delta, df = x[order[2]].copy(), f[order[2]]
            history.append(float(af))
        return {"best_x": alpha, "best_f": float(af),
                "history": np.asarray(history)}


class ACO_continuous:
    """Упрощённый непрерывный муравьиный алгоритм (разд. 11.5).

    Каждая координата дискретизируется на K=50 уровней; феромон tau[i][k] на
    уровне k координаты i; испарение tau <- (1-rho)*tau; награда -- лучшим
    муравьям итерации.
    """
    def __init__(self, problem, pop=30, iters=10000, seed=42, K=50, rho=0.1):
        self.problem = problem
        self.pop = pop
        self.iters = iters
        self.K = K
        self.rho = rho
        self.rng = np.random.default_rng(seed)

    def run(self):
        p = self.problem
        rng = self.rng
        levels = np.linspace(p.lb, p.ub, self.K)          # (K,)
        tau = np.ones((p.dim, self.K))
        best_f = np.inf
        best_x = None
        history = []
        for _ in range(self.iters):
            # построение решений муравьями
            probs = tau / tau.sum(axis=1, keepdims=True)  # (dim, K)
            ants = np.zeros((self.pop, p.dim))
            for i in range(p.dim):
                idx = np.array([rng.choice(self.K, p=probs[i]) for _ in range(self.pop)])
                ants[:, i] = levels[idx]
            f = np.array([p.f(a) for a in ants])
            # испарение
            tau *= (1 - self.rho)
            # награда лучшим муравьям
            best_ants = np.argsort(f)[:self.pop // 3]
            for a in best_ants:
                for d in range(p.dim):
                    k = int(np.argmin(np.abs(levels - ants[a, d])))
                    tau[d, k] += 1.0 / (1.0 + f[a])
            cur = float(f[best_ants[0]])
            if cur < best_f:
                best_f = cur
                best_x = ants[best_ants[0]].copy()
            history.append(best_f)
        return {"best_x": best_x, "best_f": float(best_f),
                "history": np.asarray(history)}


class GSA:
    """Гравитационный поиск: массы по приспособленности, сила F=G*m_i*m_j/r^2.

    Силы считаются векторизованно по всем парам агентов (O(pop^2) в numpy).
    """
    def __init__(self, problem, pop=30, iters=10000, seed=42, G0=100.0):
        self.problem = problem
        self.pop = pop
        self.iters = iters
        self.G0 = G0
        self.rng = np.random.default_rng(seed)

    def run(self):
        p = self.problem
        lb, ub = p.lb, p.ub
        rng = self.rng
        x = rng.uniform(lb, ub, (self.pop, p.dim))
        v = np.zeros_like(x)
        best_f = np.inf
        best_x = None
        history = []
        eps = 1e-10
        eye = np.eye(self.pop, dtype=bool)
        for it in range(self.iters):
            f = np.array([p.f(xi) for xi in x])
            if float(f.min()) < best_f:
                best_f = float(f.min())
                best_x = x[int(np.argmin(f))].copy()
            # массы (нормированные)
            m = (f.max() - f) + eps
            m = m / m.sum()
            G = self.G0 * (1.0 - it / max(1, self.iters - 1))
            # попарные разности d[i,j,:] = x[j] - x[i]
            d = x[None, :, :] - x[:, None, :]          # (pop,pop,dim)
            r2 = np.sum(d * d, axis=2) + eps            # (pop,pop)
            # ускорение: a[i] = G * sum_j ( m[j] * d[i,j] / r2[i,j] ) * rand
            # (m[i] в исходной формуле сокращается)
            coef = G * m[None, :] / r2                  # (pop,pop)
            coef[eye] = 0.0
            acc = np.sum(coef[:, :, None] * d, axis=1)  # (pop,dim)
            acc = acc * rng.random((self.pop, p.dim))
            v = 0.5 * v + acc
            x = np.clip(x + v, lb, ub)
            history.append(best_f)
        return {"best_x": best_x, "best_f": float(best_f),
                "history": np.asarray(history)}


ALGORITHMS = {
    "PSO": PSO,
    "GWO": GWO,
    "ACO": ACO_continuous,
    "GSA": GSA,
}