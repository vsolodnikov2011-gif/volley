"""Геометрия кистей по 21 точке MediaPipe.

Расстояния меряются в ширинах ладони, поэтому не зависят от того, далеко ли
человек от камеры. Углы — от вертикали: 0 — вверх, плюс — вправо.
"""
import math
from collections import deque

import numpy as np

WRIST, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 0, 5, 8, 9, 17  # номера точек
TIPS = [4, 8, 12, 16, 20]                         # кончики пальцев
CUP = TIPS + [3, 7, 11, 15, 19]                   # кончики и суставы перед ними


def length(v):
    return math.hypot(v[0], v[1])


def angle_deg(v):
    """Угол вектора от вертикали (на экране y направлен вниз)."""
    return math.degrees(math.atan2(v[0], -v[1]))


def palm_width(left, right):
    """Средняя ширина ладони двух рук, пиксели — единица длины."""
    return sum(np.linalg.norm(p[INDEX_MCP] - p[PINKY_MCP]) for p in (left, right)) / 2


def tilt_deg(left, right):
    """Наклон кистей: сумма векторов «запястье -> основание среднего пальца»."""
    return angle_deg(left[MIDDLE_MCP] - left[WRIST] + right[MIDDLE_MCP] - right[WRIST])


def cup_circle(left, right):
    """Круг «ковшика» по пальцам обеих рук, метод наименьших квадратов: (x, y, r).
    (x-a)^2 + (y-b)^2 = r^2  =>  2a*x + 2b*y + c = x^2 + y^2,  c = r^2 - a^2 - b^2."""
    p = np.vstack([left[CUP], right[CUP]])[:, :2]
    a, b, c = np.linalg.lstsq(np.column_stack([2 * p, np.ones(len(p))]),
                              (p ** 2).sum(axis=1), rcond=None)[0]
    return np.array([a, b, math.sqrt(max(c + a * a + b * b, 0))])


class VelocityMeter:
    """Скорость точки, ладоней/с: перемещение за последние WINDOW секунд, делённое
    на время. Если камера ненадолго потеряла руки, получается средняя скорость
    за весь перерыв — резкий толчок всё равно измерится."""
    WINDOW, MAX_GAP = 0.12, 0.6

    def __init__(self):
        self.history = deque()  # (время, точка)

    def update(self, point, unit, t):
        h = self.history
        if h and t - h[-1][0] > self.MAX_GAP:
            h.clear()
        h.append((t, point))
        while len(h) > 2 and t - h[0][0] > self.WINDOW:
            h.popleft()
        t0, p0 = h[0]
        return (point - p0) / unit / (t - t0) if t > t0 else np.zeros(2)
