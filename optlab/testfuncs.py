# -*- coding: utf-8 -*-
"""Тестовые функции многомерной оптимизации (лаб. 4, разд. 11.5).

Все минимизируются, размерность d = 10. Минимумы известны, что позволяет
проверить реализацию роевых алгоритмов:
    f_sphere(zeros)   = 0
    f_rastrigin(zeros)= 0
    f_rosenbrock(ones)= 0
"""
from __future__ import annotations

import numpy as np


def f_sphere(x: np.ndarray) -> float:
    return float(np.sum(x ** 2))


def f_rastrigin(x: np.ndarray) -> float:
    return float(10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def f_rosenbrock(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


FUNCTIONS = {
    "sphere": (f_sphere, (-5.12, 5.12)),
    "rastrigin": (f_rastrigin, (-5.12, 5.12)),
    "rosenbrock": (f_rosenbrock, (-5.0, 10.0)),
}


def check_functions():
    z = np.zeros(10)
    o = np.ones(10)
    assert abs(f_sphere(z)) < 1e-12, f_sphere(z)
    assert abs(f_rastrigin(z)) < 1e-12, f_rastrigin(z)
    assert abs(f_rosenbrock(o)) < 1e-12, f_rosenbrock(o)
    print("Тестовые функции: проверка минимумов пройдена.")