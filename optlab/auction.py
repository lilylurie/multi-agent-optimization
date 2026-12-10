# -*- coding: utf-8 -*-
"""Аукционный подход к распределению (лабораторная 1).

Ставка (по подсказке §8.5 методички) -- «ценность» квартиры для владельца,
скорректированная на квоту института:

    bid(i, cell) = priority(i) * match(i, cell)
                 - LAMBDA_OVER * max(0, spent(inst) + area(cell) - quota(inst))

Здесь нет денег: ставка -- приоритет (вес статуса), а «страх перерасхода»
автоматически удерживает институт в рамках квоты в распределённой схеме.

Реализованы два типа аукциона:
  * английский (открытый, повышающий) -- итерационные раунды, в каждом раунде
    каждый претендент делает ставку на лучшую доступную квартиру, победитель
    раунда забирает её, проигравшие переходят к следующей лучшей;
  * Викри (вторая цена) -- закрытые ставки, победитель платит вторую по
    величине ставку за ту же квартиру (правдивость ставок).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from optlab.problem import LAMBDA_OVER, Problem, owner_match


def _bid(prob: Problem, i: int, cell: int, spent: np.ndarray) -> float:
    inst = prob.owners[i].institute
    over = max(0.0, spent[inst] + prob.area(cell) - prob.institutes[inst].quota_m2)
    return prob.owners[i].priority * owner_match(prob, i, cell) - LAMBDA_OVER * over


def _free(prob: Problem, taken: np.ndarray, i: int) -> np.ndarray:
    cells = prob.admissible[i]
    return cells[taken[cells] == 0]


def auction_english(prob: Problem, seed: int = 42, max_rounds: int = 256) -> dict:
    """Английский аукцион: итерационные раунды с повышением ставки."""
    rng = np.random.default_rng(seed)
    n = prob.n_owners
    assign = [-1] * n
    taken = np.zeros(prob.n_cells, dtype=int)
    spent = np.zeros(prob.n_institutes)
    served = [False] * n
    rounds = 0
    messages = 0  # счётчик обменов ставками (стоимость коммуникации)

    while rounds < max_rounds:
        round_bids: List[Tuple[float, int, int]] = []
        for i in range(n):
            if served[i]:
                continue
            free = _free(prob, taken, i)
            if free.size == 0:
                continue
            best = -np.inf
            best_cell = -1
            for c in free:
                b = _bid(prob, i, int(c), spent)
                messages += 1
                if b > best:
                    best, best_cell = b, int(c)
            # Принимаем только экономически положительную ставку: ценность
            # квартиры должна перевешивать «страх перерасхода» квоты.
            if best_cell >= 0 and best > 0:
                round_bids.append((best, i, best_cell))
        if not round_bids:
            break
        # Победитель раунда -- максимальная ставка (при равенстве -- приоритет/случай).
        round_bids.sort(key=lambda t: (-t[0], -prob.owners[t[1]].priority, rng.random()))
        _, winner, cell = round_bids[0]
        assign[winner] = cell
        taken[cell] = 1
        spent[prob.owners[winner].institute] += prob.area(cell)
        served[winner] = True
        rounds += 1
        # Остальные претенденты повышают ставку на следующей лучшей квартире
        # на следующем раунде (логика цикла while выше).

    return {"assign": assign, "rounds": rounds, "messages": messages}


def auction_vickrey(prob: Problem, seed: int = 42, max_rounds: int = 256) -> dict:
    """Аукцион Викри: распределение как в повышающем аукционе, но победитель
    платит вторую по величине (закрытую) ставку за ту же квартиру.

    Распределение остаётся тем же, что и у английского аукциона, поскольку при
    честных (истинных) ставках в аукционе Викри оптимальная стратегия --
    назвать свою ценность. Различие проявляется в «цене» и в правдивости ставок.
    """
    rng = np.random.default_rng(seed)
    n = prob.n_owners
    assign = [-1] * n
    payments = [-1.0] * n
    taken = np.zeros(prob.n_cells, dtype=int)
    spent = np.zeros(prob.n_institutes)
    served = [False] * n

    # Закрытые ставки (best-case ценность) по каждой квартире -- для второй цены.
    closed: dict = {}
    for i in range(n):
        for c in prob.admissible[i]:
            closed.setdefault(int(c), []).append(
                (_bid(prob, i, int(c), np.zeros(prob.n_institutes)), i))

    rounds = 0
    while rounds < max_rounds:
        bids = []
        for i in range(n):
            if served[i]:
                continue
            free = _free(prob, taken, i)
            best, best_cell = -np.inf, -1
            for c in free:
                b = _bid(prob, i, int(c), spent)
                if b > best:
                    best, best_cell = b, int(c)
            if best_cell >= 0 and best > 0:
                bids.append((best, i, best_cell))
        if not bids:
            break
        bids.sort(key=lambda t: (-t[0], -prob.owners[t[1]].priority, rng.random()))
        _, winner, cell = bids[0]
        assign[winner] = cell
        taken[cell] = 1
        spent[prob.owners[winner].institute] += prob.area(cell)
        served[winner] = True
        # Вторая цена: вторая по величине закрытая ставка за эту квартиру.
        comps = sorted((bb for bb, ii in closed.get(cell, []) if ii != winner), reverse=True)
        payments[winner] = comps[0] if comps else _bid(prob, winner, cell, spent)
        rounds += 1

    return {"assign": assign, "payments": payments, "rounds": rounds}