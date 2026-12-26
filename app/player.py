"""Игрок: две кисти одного человека и всё, что по ним посчитано."""
import math

import cv2

import geometry as g
from ball import pass_angle
from tracking import HandPair

COLORS = [(255, 200, 60), (60, 140, 255)]  # BGR: P1 голубой, P2 оранжевый
CUP_MAX = 2.5   # ладоней: указательные пальцы дальше — руки разведены, мяч не поймать


def split_hands(hands, net_x):
    """Кисти левее сетки — первому игроку, правее — второму. Если на стороне
    больше двух, берутся самые дальние от сетки."""
    sides = [[], []]
    for p in sorted(hands, key=lambda p: -abs(p[g.WRIST][0] - net_x)):
        sides[int(p[g.WRIST][0] >= net_x)].append(p)
    return sides[0][:2], sides[1][:2]


class Player:
    def __init__(self, index):
        self.index = index                 # 0 — слева, 1 — справа
        self.label = f"P{index + 1}"
        self.color = COLORS[index]
        self.to_net = 1 if index == 0 else -1  # в какую сторону сетка
        self.pair = HandPair()
        self.arm_meter = g.VelocityMeter()     # скорость запястий
        self.flick_meter = g.VelocityMeter()   # скорость пальцев относительно запястий
        self.tilt0 = 0.0                       # обычный наклон кистей этого человека
        self.hands = None                      # данные о руках или None

    def update(self, found, t):
        """Новый результат распознавания: found — кисти игрока, t — время кадра."""
        both = self.pair.update(found, t)
        if not both:
            self.hands = None
            return
        left, right = both
        unit = g.palm_width(left, right)
        tips = (left[g.TIPS].mean(axis=0) + right[g.TIPS].mean(axis=0))[:2] / 2
        wrists = (left[g.WRIST] + right[g.WRIST])[:2] / 2
        circle = g.cup_circle(left, right)
        if self.hands:  # сглаживание, чтобы круг не дрожал
            circle = self.hands["circle"] + 0.3 * (circle - self.hands["circle"])
        self.hands = {
            "unit": unit,                 # ширина ладони, пиксели
            "point": tips,                # середина между пальцами: здесь лежит мяч
            "wrists": wrists,
            "arm_v": self.arm_meter.update(wrists, unit, t),
            "flick_v": self.flick_meter.update(tips - wrists, unit, t),
            "tilt": g.tilt_deg(left, right) - self.tilt0,
            "solid": len(found) == 2,     # обе кисти видны на самом деле
            "cup": g.length(left[g.INDEX_TIP] - right[g.INDEX_TIP]) <= CUP_MAX * unit,
            "circle": circle,
        }

    def learn_tilt(self, dt):
        """Во время отсчёта игрок просто держит руки: этот наклон считаем нулём."""
        self.tilt0 += (1 - math.exp(-dt / 0.5)) * self.hands["tilt"]

    def draw(self, frame):
        """Круг ковшика и стрелка — куда полетит мяч."""
        if not self.hands or not self.hands["cup"]:
            return
        x, y, r = self.hands["circle"]
        if r < frame.shape[1]:
            cv2.circle(frame, (int(x), int(y)), int(r), self.color, 2)
        x, y = self.hands["point"]
        a = math.radians(pass_angle(self.hands["tilt"], self.to_net))
        cv2.arrowedLine(frame, (int(x), int(y)),
                        (int(x + 120 * math.sin(a)), int(y - 120 * math.cos(a))), self.color, 3)
