"""Мяч: падение, захват руками, толчок, полёт. Пиксели, y вниз."""
import math

import numpy as np

from geometry import angle_deg, length

G = 1.6              # гравитация, высот кадра / с^2
FLOOR_Y = 0.99       # пол, доля высоты кадра

# захват и удержание
CATCH_R = 1.5        # ладоней: мяч ближе к рукам — пойман
CATCH_MEMORY = 0.15  # с: ловят и руки, которые камера потеряла только что
MIN_HOLD = 0.10      # с: сразу после захвата движение рук ещё не толчок
HOLD_MAX = 0.35      # с: дольше без толчка — задержка мяча
PUSH_MAX = 0.30      # с: дольше толчок не длится
LOST_GRACE = 0.35    # с: сколько мяч ждёт рук, потерянных камерой
FOLLOW_T = 0.06      # с: насколько плавно мяч идёт за руками
V_MIN = 2.0          # ладоней/с: слабее — не толчок
DROP = 0.6           # мяч вылетает, когда скорость рук упала до 60% пика
TRUST_SPEED = 6.0    # ладоней/с: быстрее — кисти смазаны, наклону не верим

# сила и направление
TRAVEL_K, TRAVEL_MAX = 2.0, 3.0   # вес размаха рук и его предел, ладоней
BLIND_POWER = 12.0                # сила, если руки после толчка не нашлись
POWER_STEPS = [15, 35, 70]        # границы сил 1|2|3|4 (по 44 настоящим пасам)
DEPTH = [0.30, 0.55, 0.80, 1.50]  # где мяч упадёт: доля пути от сетки до края
REF_DEG = 40                      # угол паса, для которого верна DEPTH
MOVE_W, TILT_GAIN = 0.7, 2.0      # вес движения рук; усиление наклона кистей
MOVE_MIN = 1.0                    # ладоней: меньшее движение не учитываем
NET_BIAS = 10                     # градусов: каждый пас чуть наклонён к сетке
ANGLE_MAX = 80

IDLE, INCOMING, HELD, FLY = range(4)  # нет мяча, можно ловить, в руках, летит


def pass_angle(tilt, to_net, move=(0, 0)):
    """Угол паса: 70% — куда двигались руки, 30% — наклон кистей, и +10° к сетке."""
    angle = TILT_GAIN * tilt
    if length(move) >= MOVE_MIN and move[1] < 0:
        angle = MOVE_W * angle_deg(move) + (1 - MOVE_W) * angle
    return max(-ANGLE_MAX, min(ANGLE_MAX, angle + to_net * NET_BIAS))


class Ball:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.r = int(0.06 * h)
        self.floor = FLOOR_Y * h
        self.state = IDLE
        self.pos = self.vel = np.zeros(2)
        self.spin = 0.0      # поворот рисунка, градусы
        self.trail = []      # последние положения
        self.last = None     # последние увиденные руки
        self.unseen = 0.0    # сколько секунд рук не видно

    def serve(self, x):
        """Мяч падает сверху в точке x."""
        self.pos, self.vel = np.array([x, -self.r], float), np.zeros(2)
        self.trail, self.last = [], None
        self.state = INCOMING

    def update(self, dt, hands):
        """Один кадр. hands — руки того, чей мяч (Player.hands), или None.
        Возвращает ошибку игрока ("HELD BALL", "LOST BALL") или None."""
        if hands:
            self.last, self.unseen = hands, 0.0
        else:
            self.unseen += dt
        if self.state == HELD:
            self.age += dt
            return self._hold(dt, hands) if hands else self._hold_blind(dt)
        if self.state != IDLE:
            self.vel = self.vel + [0, G * self.h * dt]
            self.pos = self.pos + self.vel * dt
            self.trail = (self.trail + [self.pos])[-14:]
            self.spin += 0.6 * math.degrees(self.vel[0] / self.r) * dt
        if self.state == INCOMING and self.vel[1] > 0 and self.unseen < CATCH_MEMORY:
            self._try_catch(self.last)

    def _try_catch(self, hands):
        if (hands and hands["cup"]
                and length(self.pos - hands["point"]) < CATCH_R * hands["unit"]):
            self.state = HELD
            self.pos = self.anchor = hands["point"]   # anchor — откуда начнётся толчок
            self.tilt = hands["tilt"]
            self.to_net = 1 if self.pos[0] < self.w / 2 else -1
            self.age = self.hold_t = self.push_t = 0.0
            self.peak = self.travel = 0.0             # пик скорости и размах рук
            self.low = self.high = None               # границы движения запястий
            self.hands_v = np.zeros(2)                # скорость рук, пикс/с

    def _hold(self, dt, hands):
        """Мяч в руках: ждём толчок вверх и измеряем его."""
        unit, wrists = hands["unit"], hands["wrists"]
        # Мяч идёт со скоростью рук и плавно подтягивается к их точке.
        if self.age <= dt:
            self.pos = hands["point"]
        else:
            self.pos = self.pos + self.hands_v * dt
            self.pos = self.pos + (hands["point"] - self.pos) * (1 - math.exp(-dt / FOLLOW_T))

        if self.low is None:
            self.low = self.high = wrists
        self.low, self.high = np.minimum(self.low, wrists), np.maximum(self.high, wrists)
        self.travel = length(self.high - self.low) / unit

        move = hands["arm_v"] + hands["flick_v"]
        self.hands_v = move * unit
        speed = length(hands["arm_v"]) + length(hands["flick_v"])
        push = speed if move[1] <= 0 else 0.0         # толчок — только вверх
        if self.age >= MIN_HOLD:
            self.peak = max(self.peak, push)

        trusted = hands["solid"] and speed < TRUST_SPEED
        if self.peak < V_MIN:                         # толчок ещё не начался
            if trusted:
                self.anchor, self.tilt = self.pos, hands["tilt"]
            self.hold_t += dt
            if self.hold_t >= HOLD_MAX:
                self.state = IDLE
                return "HELD BALL"
        else:
            self.push_t += dt
            if push < DROP * self.peak or self.push_t >= PUSH_MAX:   # толчок закончился
                if trusted:
                    self.tilt = hands["tilt"]
                self._release((self.pos - self.anchor) / unit)

    def _hold_blind(self, dt):
        """Камера потеряла руки (смаз): мяч летит с их скоростью и ждёт."""
        self.pos = np.clip(self.pos + self.hands_v * dt, 0, [self.w, self.h])
        if self.unseen < LOST_GRACE:
            return
        if self.peak < V_MIN and self.hands_v[1] > self.last["unit"]:
            self.state = IDLE                         # толчка не было, руки опустили
            return "LOST BALL"
        self.peak = max(self.peak, BLIND_POWER - TRAVEL_K * min(self.travel, TRAVEL_MAX))
        self._release((0, 0))

    def _release(self, move):
        """Вылет. move — перемещение рук за толчок, ладоней."""
        power = self.peak + TRAVEL_K * min(self.travel, TRAVEL_MAX)
        level = sum(power >= step for step in POWER_STEPS)      # 0..3
        a = math.radians(pass_angle(self.tilt, self.to_net, move))
        self.vel = self._speed(level) * np.array([math.sin(a), -math.cos(a)])
        self.trail = []
        self.state = FLY

    def _speed(self, level):
        """Скорость, при которой пас под углом a = REF_DEG упадёт на DEPTH[level].
        D — расстояние до точки падения, dh — на сколько она ниже мяча:
            D = v*sin(a)*t,   dh = -v*cos(a)*t + g*t^2/2
            =>  v^2 = g*D^2 / (2*sin(a)^2 * (dh + D/tan(a)))."""
        D = abs(self.w / 2 - self.pos[0]) + DEPTH[level] * self.w / 2
        dh = max(self.floor - self.r - self.pos[1], 0)
        a = math.radians(REF_DEG)
        return math.sqrt(G * self.h * D * D / (2 * math.sin(a) ** 2 * (dh + D / math.tan(a))))
