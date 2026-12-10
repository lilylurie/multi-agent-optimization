# -*- coding: utf-8 -*-
"""Сериализация данных варианта в JSON и обратно.

Данные генерируются один раз (make_data.py) и больше не пересобираются между
лабораторными -- требование гл. 6 методички. Проверка неизменности -- sha256.
"""
from __future__ import annotations

import json
from typing import Dict, List

import numpy as np

from optlab.problem import (Apartment, Institute, Owner, Problem,
                            build_institutes, build_owners, build_problem)


def problem_to_dict(prob: Problem) -> Dict:
    fund = [
        {"cell": a.cell, "building": a.building, "floor": a.floor,
         "col": a.col, "rooms": a.rooms, "area": a.area}
        for a in prob.fund
    ]
    institutes = [
        {"name": inst.name, "stakes": inst.stakes, "quota_m2": inst.quota_m2,
         "commission": inst.commission}
        for inst in prob.institutes
    ]
    owners = [
        {"idx": o.idx, "institute": o.institute, "status": o.status,
         "priority": o.priority, "rooms_wanted": o.rooms_wanted,
         "preferred_buildings": list(o.preferred_buildings) if o.preferred_buildings else None,
         "floor_range": list(o.floor_range) if o.floor_range else None}
        for o in prob.owners
    ]
    admissible = [arr.tolist() for arr in prob.admissible]
    return {
        "quota_sum": prob.quota_sum,
        "fund": fund,
        "institutes": institutes,
        "owners": owners,
        "admissible": admissible,
    }


def dict_to_problem(d: Dict) -> Problem:
    fund = [Apartment(cell=a["cell"], building=a["building"], floor=a["floor"],
                      col=a["col"], rooms=a["rooms"], area=a["area"])
            for a in d["fund"]]
    institutes = [Institute(name=i["name"], stakes=i["stakes"],
                            quota_m2=i["quota_m2"], commission=i["commission"])
                  for i in d["institutes"]]
    owners = [Owner(idx=o["idx"], institute=o["institute"], status=o["status"],
                    priority=o["priority"], rooms_wanted=o["rooms_wanted"],
                    preferred_buildings=tuple(o["preferred_buildings"])
                        if o.get("preferred_buildings") else None,
                    floor_range=tuple(o["floor_range"])
                        if o.get("floor_range") else None)
              for o in d["owners"]]
    admissible = [np.asarray(a, dtype=int) for a in d["admissible"]]
    prob = Problem(fund=fund, institutes=institutes, owners=owners,
                   quota_sum=d["quota_sum"])
    prob.apartments_by_cell = {a.cell: a for a in fund}
    prob.admissible = admissible
    return prob


def save_problem(prob: Problem, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(problem_to_dict(prob), fh, ensure_ascii=False, indent=1)


def load_problem(path: str) -> Problem:
    with open(path, "r", encoding="utf-8") as fh:
        return dict_to_problem(json.load(fh))