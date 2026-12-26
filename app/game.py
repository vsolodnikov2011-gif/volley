"""Правила: подача, перелёт через сетку, очки, матч до 11.

Фазы: wait — ждём, пока оба поднимут руки; serve — мяч падает подающему;
held — мяч в руках; fly — летит после паса; over — матч окончен.
"""
import math

import numpy as np

from ball import FLY, HELD, IDLE, INCOMING
from geometry import length
from sounds import play

NET_TOP = 0.55       # верх сетки, доля высоты кадра
NET_W = 0.012        # половина толщины сетки
CLOTH = (0.25, 0.7)  # удар о полотно: сколько скорости остаётся поперёк и вдоль
TAPE = (0.35, 0.5)   # то же для троса наверху
PAUSE = 1.5          # с: показываем итог розыгрыша
COUNTDOWN = 3.0      # с: отсчёт перед подачей
TARGET, MARGIN = 11, 2  # матч до 11 с разницей 2
LONG_RALLY = 10      # пасов: за такой розыгрыш аплодисменты


class Game:
    def __init__(self, w, h, players, ball):
        self.w, self.players, self.ball = w, players, ball
        self.net_x, self.net_top, self.net_w = w / 2, NET_TOP * h, NET_W * h
        self.score = [0, 0]
        self.phase = "wait"
        self.server = 0         # кто подаёт
        self.owner = None       # чей мяч: кто ловит или держит
        self.sender = None      # кто сделал последний пас
        self.touches = 0        # пасов в розыгрыше
        self.net_touch = False  # пас задел сетку
        self.since_end = PAUSE  # сколько секунд прошло после розыгрыша
        self.ready = 0.0        # сколько секунд оба держат руки поднятыми
        self.result = ""        # чем кончился розыгрыш
        self.gesture = ("rest", 0)  # жест рефери и сторона

    @property
    def finished(self):
        return self.phase == "over" and self.since_end >= PAUSE

    def side(self, x):
        return int(x >= self.net_x)

    def raised(self, player):
        """Руки игрока видны и подняты выше сетки."""
        return player.hands is not None and player.hands["point"][1] < self.net_top

    def update(self, dt):
        ball = self.ball
        self.since_end += dt
        if self.phase == "wait" and self.since_end >= PAUSE:
            self._countdown(dt)
            return

        x_before = ball.pos[0]
        hands = None if self.owner is None else self.players[self.owner].hands
        fault = ball.update(dt, hands)

        if self.phase == "held":
            if fault:
                self._end(1 - self.owner, fault, "catch", self.owner)
            elif ball.state == FLY:      # пас
                self.phase = "fly"
                self.sender, self.owner = self.owner, None
                self.net_touch = False
                self.touches += 1
                play("touch")
        elif self.phase in ("serve", "fly"):
            if ball.state == HELD:
                self.phase = "held"
                return
            if self.phase == "fly":
                self._hit_net(x_before)
                if self.owner is None and self.side(ball.pos[0]) != self.sender:
                    self.owner = 1 - self.sender   # перелетел: теперь ловит соперник
                    ball.state, ball.last = INCOMING, None
            if ball.pos[1] + ball.r >= ball.floor:
                self._landed(out=False)
            elif not -ball.r <= ball.pos[0] <= self.w + ball.r:
                self._landed(out=ball.pos[1] < self.net_top)  # выше сетки — аут

    def _countdown(self, dt):
        """Оба подняли руки — отсчёт и подача; опустили — отсчёт сначала."""
        self.gesture = ("serve", self.server)
        if not all(self.raised(p) for p in self.players):
            self.ready = 0.0
            return
        self.ready += dt
        for p in self.players:
            p.learn_tilt(dt)
        if self.ready >= COUNTDOWN:
            lo = self.ball.r + self.server * self.net_x      # своя половина подающего
            x = self.players[self.server].hands["point"][0]
            self.ball.serve(min(max(x, lo), lo + self.net_x - 2 * self.ball.r))
            self.phase, self.gesture = "serve", ("rest", 0)
            self.owner, self.sender = self.server, None
            self.touches, self.ready = 0, 0.0
            play("whistle")

    def _hit_net(self, x_before):
        """Мяч — круг, сетка — вертикальный отрезок. Если они пересеклись, скорость
        делится на две части: вдоль нормали n (отражается) и вдоль сетки (гасится)."""
        ball = self.ball
        d = ball.pos - [self.net_x, self.net_top]     # от верха сетки к мячу
        tape = d[1] <= 0
        if tape:                         # мяч над сеткой: нормаль от троса к мячу
            distance = max(length(d), 1e-6)
            n = d / distance
        else:                            # сбоку от полотна: нормаль горизонтальна
            n = np.array([1.0 if x_before > self.net_x else -1.0, 0.0])
            distance = d @ n
        across = (ball.vel @ n) * n
        along = ball.vel - across
        reach = ball.r + self.net_w
        if distance >= reach or ball.vel @ n >= 0:    # не касается или уже отлетает
            return
        bounce, friction = TAPE if tape else CLOTH
        ball.vel = -bounce * across + friction * along
        ball.pos = ball.pos + (reach - distance) * n  # вытолкнуть из сетки
        if tape and abs(ball.vel[0]) < 0.5 * ball.r:  # на тросе мяч лежать не может
            ball.vel[0] = math.copysign(0.5 * ball.r, ball.vel[0])
        self.net_touch = True

    def _landed(self, out):
        """Мяч упал на пол или ушёл за край кадра (out — выше сетки)."""
        side = self.side(self.ball.pos[0])
        gesture = "out" if out else "in"
        if self.phase == "serve":
            self._end(1 - self.server, "MISSED SERVE", gesture, side)
        elif self.owner is None:         # не перелетел сетку
            if self.net_touch:
                self._end(1 - self.sender, "NET", "net", side)
            else:
                self._end(1 - self.sender, "NOT OVER", gesture, side)
        elif out:
            self._end(1 - self.sender, "OUT", gesture, side)
        else:                            # эйс — подачу соперника никто не поймал
            self._end(self.sender, "ACE" if self.touches == 1 else "BALL IN", gesture, side)

    def _end(self, winner, result, gesture, side):
        """Розыгрыш окончен: очко winner, он же подаёт дальше."""
        self.score[winner] += 1
        self.server, self.owner = winner, None
        self.result, self.since_end = result, 0.0
        self.gesture = (gesture, side)
        self.ball.state = IDLE
        if self.score[winner] >= TARGET and self.score[winner] - self.score[1 - winner] >= MARGIN:
            self.phase = "over"
            play("victory")
        else:
            self.phase = "wait"
            play("applause" if result == "ACE" or self.touches >= LONG_RALLY else "whistle")
