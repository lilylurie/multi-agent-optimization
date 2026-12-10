# -*- coding: utf-8 -*-
"""Построение усечённого фонда для тяжёлых траекторных методов (лаб. 2).

Методичка (§9.4) прямо советует выполнять прогоны tabu/отжига на усечённом
фонде (например, 2 обычных и 1 элитный дом), чтобы 10 000 итераций считались
быстро. Усечение -- это выбор подмножества подъездов и владельцев, а не
перегенерация данных: идентификаторы ячеек сохраняются.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from optlab.problem import Problem, admissible_cells


def truncated_problem(prob: Problem, buildings_subset: Sequence[int],
                      n_owners: int) -> Problem:
    """Возвращает Problem с подмножеством подъездов и первых n_owners владельцев.

    Ячейки перенумеровываются в 0..m-1, чтобы массивы (area_by_cell,
    cell_owner и т.п.) оставались плотными.
    """
    bset = set(buildings_subset)
    fund = [a for a in prob.fund if a.building in bset]
    # Перенумерация ячеек с сохранением порядка.
    old_to_new = {a.cell: new for new, a in enumerate(sorted(fund, key=lambda x: x.cell))}
    for a in fund:
        a.cell = old_to_new[a.cell]
    # Институты оставляем все; квоты и лимиты не трогаем (единый вариант).
    owners = prob.owners[:n_owners]

    out = Problem(fund=fund, institutes=prob.institutes, owners=owners,
                  quota_sum=prob.quota_sum)
    out.apartments_by_cell = {a.cell: a for a in fund}
    out.admissible = []
    for o in owners:
        cells = admissible_cells(o, fund)
        out.admissible.append(np.asarray(cells, dtype=int))
    return out