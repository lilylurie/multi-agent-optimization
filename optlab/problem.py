# -*- coding: utf-8 -*-
"""Модель сквозной задачи «распределение квартир между институтами».

Построена по главам 3-4 и Приложению 5 учебно-методического пособия
«Мультиагентные технологии решения оптимизационных задач» (ИГУ, 2026).

Объекты модели:
  * фонд -- 7 подъездов по 12 этажей, 5 квартир на этаже; первый этаж
    коммерческий и в распределение не входит (итого 385 квартир);
  * институты -- 10 организаций ИНЦ СО РАН с числом научных ставок n_i и
    квотой q_i (в м2) пропорционально доле ставок от общего фонда R;
  * владельцы -- 256 претендентов, у каждого статус (вес), желаемое число
    комнат, приоритетные подъезды и допустимый диапазон этажей.

Все численные параметры взяты из методички; детерминированная генерация
гарантирует воспроизводимость по seed (проверяется sha256 файла данных).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Геометрия фонда (константы, общие для всех вариантов).
# ---------------------------------------------------------------------------
BUILDINGS = 7      # подъездов
FLOORS = 12        # этажей всего (первый -- коммерческий)
COLS = 5           # квартир на этаже
LIVING_FLOORS = 11  # этажи 2..12

# Площадь квартиры по типу подъезда и столбцу (порядок столбцов 0..4).
# Обычный дом:   [99, 61, 41, 61, 99]
# Элитный дом:   [110, 72, 47, 72, 110]
# Число комнат по столбцу одинаково для всех домов: [3, 2, 1, 2, 3]
AREA_NORMAL = np.array([99, 61, 41, 61, 99])
AREA_ELITE = np.array([110, 72, 47, 72, 110])
ROOMS_PER_COL = np.array([3, 2, 1, 2, 3])

# Номера подъездов: 0..2 -- обычные, 3..6 -- элитные.
N_NORMAL_BUILDINGS = 3
# Один из элитных подъездов (первый элитный) имеет угловой столбец 140 м2.
ELITE_CORNER_BUILDING = 3
CORNER_AREA = 140.0


@dataclass
class Apartment:
    """Квартира фонда.

    cell -- уникальный номер ячейки 0..384 (позиционное кодирование хромосомы);
    building, floor, col -- физические координаты (этаж 2..12, столбец 0..4);
    rooms, area -- характеристики, получаемые по правилам генерации.
    """
    cell: int
    building: int
    floor: int
    col: int
    rooms: int
    area: float

    def __repr__(self) -> str:  # pragma: no cover - вспомогательный вывод
        return (f"Apartment(cell={self.cell}, bld={self.building}, "
                f"fl={self.floor}, col={self.col}, rooms={self.rooms}, "
                f"area={self.area})")


@dataclass
class Institute:
    """Институт с числом ставок, квотой в м2 и лимитом квартир."""
    name: str
    stakes: int                 # число научных ставок n_i
    quota_m2: float             # квота q_i в м2
    commission: int             # максимальное число квартир k_i (округление вверх)


@dataclass
class Owner:
    """Претендент на квартиру.

    Вес priority -- статус владельца (д.т.н. 1.0, к.т.н. 0.8, директор 0.9,
    остальные 0.5). Поля хотелок задают допустимое множество квартир A_i.
    """
    idx: int
    institute: int
    status: str
    priority: float
    rooms_wanted: int
    preferred_buildings: Optional[Tuple[int, ...]]  # None => любой подъезд
    floor_range: Optional[Tuple[int, int]]          # None => любой этаж

    def __repr__(self) -> str:  # pragma: no cover
        return f"Owner(idx={self.idx}, inst={self.institute}, status={self.status})"


@dataclass
class Problem:
    """Полное описание одного варианта (данные фиксированы на весь курс)."""
    fund: List[Apartment]
    institutes: List[Institute]
    owners: List[Owner]
    quota_sum: float = 0.0          # сумма квот в м2 (= R)
    apartments_by_cell: dict = field(default_factory=dict)
    # admissible[i] -- список номеров ячеек, допустимых для владельца i.
    admissible: List[np.ndarray] = field(default_factory=list)

    def area(self, cell: int) -> float:
        return self.apartments_by_cell[cell].area

    def rooms(self, cell: int) -> int:
        return self.apartments_by_cell[cell].rooms

    def building(self, cell: int) -> int:
        return self.apartments_by_cell[cell].building

    def floor(self, cell: int) -> int:
        return self.apartments_by_cell[cell].floor

    @property
    def n_owners(self) -> int:
        return len(self.owners)

    @property
    def n_cells(self) -> int:
        return len(self.fund)

    @property
    def n_institutes(self) -> int:
        return len(self.institutes)

    # -- вспомогательные массивы (кэшируются при первом обращении) ----------
    def area_by_cell(self) -> np.ndarray:
        out = np.zeros(self.n_cells)
        for a in self.fund:
            out[a.cell] = a.area
        return out

    def institute_of_owner(self, i: int) -> Institute:
        return self.institutes[self.owners[i].institute]


# ---------------------------------------------------------------------------
# Правила генерации фонда (разд. 4 и Приложение 5).
# ---------------------------------------------------------------------------
def build_fund(corner_upgrade: bool = True) -> List[Apartment]:
    """Строит фонд из 385 квартир.

    Номер ячейки (правило Прил. 5, п.1):
        a = (дом-1)*55 + (этаж-2)*5 + (столбец-1), дом 1..7, этаж 2..12, столбец 1..5.
    """
    fund: List[Apartment] = []
    for b in range(BUILDINGS):
        is_elite = b >= N_NORMAL_BUILDINGS
        for fl in range(2, FLOORS + 1):          # этажи 2..12
            for col in range(COLS):
                if is_elite:
                    area = AREA_ELITE[col]
                    # Угловой столбец (0-й) в элитном подъезде 3 -> 140 м2.
                    if corner_upgrade and b == ELITE_CORNER_BUILDING and col == 0:
                        area = CORNER_AREA
                else:
                    area = AREA_NORMAL[col]
                cell = (b) * (LIVING_FLOORS * COLS) + (fl - 2) * COLS + col
                fund.append(Apartment(
                    cell=cell, building=b, floor=fl, col=col,
                    rooms=int(ROOMS_PER_COL[col]), area=float(area),
                ))
    return fund


def _institute_names() -> List[str]:
    return ["ИДСТУ", "ИЗК", "ИСЗФ", "ИГ", "ИГХ",
            "ЛИН", "ИСЭМ", "ИрИХ", "СИФИБР", "ИФ-ИЛФ"]


def build_institutes(fund: List[Apartment], n_institutes: int,
                     stakes: Sequence[int], total_area: float) -> List[Institute]:
    """Квоты по числу ставок: q_i = R * n_i / sum(n_i).

    Комиссия k_i -- максимальное число квартир, округление вверх до целого
    (воспроизводит эффект «256 из 255»).
    """
    stakes = list(stakes)
    assert len(stakes) == n_institutes
    total_stakes = float(sum(stakes))
    names = _institute_names()
    # Средняя площадь квартиры нужна, чтобы перевести квоту в число квартир.
    mean_area = float(np.mean([a.area for a in fund]))
    out: List[Institute] = []
    for i in range(n_institutes):
        q = total_area * stakes[i] / total_stakes
        commission = int(np.ceil(q / mean_area))
        out.append(Institute(name=names[i], stakes=stakes[i],
                             quota_m2=round(float(q), 2), commission=commission))
    return out


def _status_mix(weights: Sequence[float]) -> List[Tuple[str, float]]:
    """Список (статус, вес) в порядке status_mix из конфига."""
    order = ["докт.", "канд.", "директор", "остальные"]
    w_map = {"докт.": 1.0, "канд.": 0.8, "директор": 0.9, "остальные": 0.5}
    return [(order[i], w_map[order[i]]) for i in range(len(order))]


def build_owners(rng: np.random.Generator, n_owners: int, institutes: List[Institute],
                 status_mix: Sequence[float], min_rooms: int, max_rooms: int) -> List[Owner]:
    """Генерация владельцев (правила Прил. 5, п.п. 4-5).

    * 60% владельцев -- три приоритетных подъезда, 40% -- любой;
    * число комнат -- 1:4, 2:4, 3:2;
    * этажи -- 60% «любой», 40% -- диапазон из 2..5 этажей;
    * статус задаёт вес (см. _status_mix).
    """
    categories = _status_mix(status_mix)                 # (статус, вес)
    status_mix = list(status_mix)
    mix_sum = float(sum(status_mix))
    status_p = np.array(status_mix, dtype=float) / mix_sum
    status_names = [c[0] for c in categories]
    status_w = [c[1] for c in categories]

    # Назначаем владельцев институтам пропорционально числу ставок.
    total = sum(inst.stakes for inst in institutes)
    inst_of = np.zeros(n_owners, dtype=int)
    cursor = 0
    for i, inst in enumerate(institutes):
        n_for_inst = max(1, round(n_owners * inst.stakes / total))
        inst_of[cursor:cursor + n_for_inst] = i
        cursor += n_for_inst
    # остаток (если округления не покрыли n_owners) добиваем случайно
    if cursor < n_owners:
        inst_of[cursor:] = rng.integers(0, len(institutes), size=n_owners - cursor)

    owners: List[Owner] = []
    for idx in range(n_owners):
        cat = int(rng.choice(len(categories), p=status_p))
        status_name = status_names[cat]
        priority = float(status_w[cat])
        rooms = int(rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2]))
        # подъезды
        if rng.random() < 0.6:
            pref = tuple(sorted(rng.choice(BUILDINGS, size=3, replace=False).tolist()))
        else:
            pref = None
        # этажи
        if rng.random() < 0.4:
            lo = int(rng.integers(2, FLOORS))              # 2..11
            span = int(rng.integers(2, 6))                 # 2..5 этажей
            hi = min(lo + span - 1, FLOORS)
            floor_range = (lo, hi)
        else:
            floor_range = None
        owners.append(Owner(idx=idx, institute=int(inst_of[idx]), status=status_name,
                            priority=priority, rooms_wanted=rooms,
                            preferred_buildings=pref, floor_range=floor_range))
    return owners


def admissible_cells(owner: Owner, fund: List[Apartment]) -> List[int]:
    """Допустимое множество A_i: квартиры, подходящие владельцу по комнатам,
    подъезду и этажу (фильтрация «бесплатно» обеспечивает часть ограничений).
    """
    out = []
    for a in fund:
        if a.rooms != owner.rooms_wanted:
            continue
        if owner.preferred_buildings is not None and a.building not in owner.preferred_buildings:
            continue
        if owner.floor_range is not None and not (owner.floor_range[0] <= a.floor <= owner.floor_range[1]):
            continue
        out.append(a.cell)
    return out


def build_problem(rng: np.random.Generator, config: dict) -> Problem:
    """Собирает Problem из конфига варианта (см. configs/var5.yaml)."""
    fund = build_fund(corner_upgrade=config["fund"]["corner_upgrade"])
    total_area = float(config["fund"]["total_area"])
    stakes = _stakes_for(config["quotas"]["institutions"])
    institutes = build_institutes(fund, config["quotas"]["institutions"], stakes, total_area)
    owners = build_owners(
        rng, config["owners"]["count"], institutes,
        config["owners"]["status_mix"],
        config["owners"]["min_rooms"], config["owners"]["max_rooms"],
    )
    prob = Problem(fund=fund, institutes=institutes, owners=owners, quota_sum=total_area)
    prob.apartments_by_cell = {a.cell: a for a in fund}
    prob.admissible = [np.asarray(admissible_cells(o, fund), dtype=int) for o in owners]
    return prob


def _stakes_for(n_institutes: int) -> List[int]:
    """Число ставок для 10 институтов (пример из разд. 4.2 методички)."""
    if n_institutes == 10:
        return [83, 150, 300, 85, 72, 80, 78, 74, 88, 70]
    raise ValueError(f"Нет предопределённых ставок для {n_institutes} институтов")


# ---------------------------------------------------------------------------
# Оракул: проверка допустимости и целевая функция.
# ---------------------------------------------------------------------------
# Коэффициенты штрафной функции (разд. 4.5, 10.5).
LAMBDA_OVER = 3.0     # штраф за перерасход квоты (м2)
MU_VIOL = 10.0        # штраф за нарушение ограничений 1-3


def decode_solution(prob: Problem, assign: Sequence[int]) -> Tuple[List[int], List[int]]:
    """Декодирует позиционную хромосому в списки владельцев и ячеек.

    assign -- массив длины n_owners, assign[i] = номер ячейки или -1 (нет квартиры).
    Возвращает (владельцы, квартиры): списки для непустых назначений.
    """
    owners_i = []
    cells = []
    for i, c in enumerate(assign):
        if c is not None and int(c) >= 0:
            owners_i.append(i)
            cells.append(int(c))
    return owners_i, cells


def evaluate(prob: Problem, assign: Sequence[int], lambda_over: float = LAMBDA_OVER,
             mu: float = MU_VIOL):
    """Вычисляет целевую функцию и метрики допустимости.

    assign[i] = ячейка или -1/None (владелец без квартиры).
    Возвращает dict с полями score, satisfaction, quota_over, duplicates,
    owners_served, n_violations.
    """
    area_by_cell = prob.area_by_cell()
    score = 0.0
    spent = np.zeros(prob.n_institutes)        # израсходованная площадь по институтам
    owner_served = np.zeros(prob.n_owners, dtype=int)
    cell_taken = np.zeros(prob.n_cells, dtype=int)
    satisfied = 0                              # число удовлетворённых хотелок
    for i in range(prob.n_owners):
        c = assign[i]
        if c is None or int(c) < 0:
            continue
        c = int(c)
        a = prob.apartments_by_cell[c]
        owner = prob.owners[i]
        # Совпадение хотелок (0..1): комнаты/подъезд/этаж.
        m_rooms = 1.0 if a.rooms == owner.rooms_wanted else 0.0
        if owner.preferred_buildings is not None:
            m_bld = 1.0 if a.building in owner.preferred_buildings else 0.0
        else:
            m_bld = 1.0
        if owner.floor_range is not None:
            m_fl = 1.0 if owner.floor_range[0] <= a.floor <= owner.floor_range[1] else 0.0
        else:
            m_fl = 1.0
        match = 0.5 * m_rooms + 0.3 * m_bld + 0.2 * m_fl
        score += owner.priority * match
        if m_rooms and m_bld and m_fl:
            satisfied += 1
        owner_served[i] = 1
        cell_taken[c] += 1
        spent[owner.institute] += a.area

    quota_over = np.maximum(0.0, spent - np.array([inst.quota_m2 for inst in prob.institutes]))
    dups = int(np.sum(cell_taken > 1))           # квартира выдана дважды
    # owners_served -- скольких удалось обеспечить жильём (<= n_owners).
    n_violations = int(np.sum(cell_taken > 1)) + int(np.sum(owner_served > 1))
    fitness = score - lambda_over * float(np.sum(quota_over)) - mu * n_violations
    return {
        "score": float(score),
        "fitness": float(fitness),
        "satisfied": int(satisfied),
        "owners_served": int(np.sum(owner_served)),
        "quota_over_m2": float(np.sum(quota_over)),
        "duplicates": dups,
        "n_violations": n_violations,
        "spent": spent.tolist(),
    }


def delta_for_owner(prob: Problem, assign: Sequence[int], i: int,
                    new_cell: int) -> float:
    """Изменение целевой функции при переводе владельца i на новую квартиру.

    Используется окрестностями локального поиска и метаэвристик.
    """
    return prob.owners[i].priority * owner_match(prob, i, new_cell)


def owner_match(prob: Problem, i: int, cell: int) -> float:
    """Доля совпавших хотелок (0..1): комнаты (0.5) + подъезд (0.3) + этаж (0.2)."""
    a = prob.apartments_by_cell[cell]
    owner = prob.owners[i]
    m_rooms = 1.0 if a.rooms == owner.rooms_wanted else 0.0
    if owner.preferred_buildings is not None:
        m_bld = 1.0 if a.building in owner.preferred_buildings else 0.0
    else:
        m_bld = 1.0
    if owner.floor_range is not None:
        m_fl = 1.0 if owner.floor_range[0] <= a.floor <= owner.floor_range[1] else 0.0
    else:
        m_fl = 1.0
    return 0.5 * m_rooms + 0.3 * m_bld + 0.2 * m_fl