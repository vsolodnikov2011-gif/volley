"""Всё рисование. На игру не влияет: только показывает то, что посчитано."""
import math
import os

import cv2
import numpy as np

from ball import HELD, IDLE
from game import COUNTDOWN, PAUSE, TARGET

WHITE, BLACK, GRAY = (255, 255, 255), (0, 0, 0), (40, 40, 40)  # цвета в порядке BGR
YELLOW, RED, GREEN, SKIN = (0, 230, 255), (60, 60, 255), (80, 230, 80), (150, 185, 230)

# картинка мяча с прозрачным фоном (через numpy: imread не понимает русские пути)
BALL = cv2.imdecode(np.fromfile(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                             "ball.png"), np.uint8), cv2.IMREAD_UNCHANGED)

# Жесты рефери: (локоть, кисть) относительно плеча, в долях высоты кадра.
ARM_DOWN = ((0.012, 0.065), (0.018, 0.125))
ARMS = {
    "rest": ARM_DOWN,
    "serve": ((0.060, -0.010), (0.120, -0.030)),   # рука в сторону подающего
    "in": ((0.050, 0.040), (0.100, 0.085)),        # вниз, на площадку
    "out": ((0.055, 0.015), (0.055, -0.045)),      # обе руки вверх
    "net": ((0.035, -0.045), (0.030, -0.110)),     # на верх сетки
    "catch": ((0.020, 0.060), (0.075, 0.000)),     # ладонь вверх: задержка
}


def text(frame, s, x, y, scale=0.9, color=WHITE):
    """Надпись с чёрной обводкой, центр в точке (x, y)."""
    font, thick = cv2.FONT_HERSHEY_SIMPLEX, int(2 * scale) + 1
    (tw, th), _ = cv2.getTextSize(s, font, scale, thick)
    org = (int(x - tw / 2), int(y + th / 2))
    cv2.putText(frame, s, org, font, scale, BLACK, thick + 4, cv2.LINE_AA)
    cv2.putText(frame, s, org, font, scale, color, thick, cv2.LINE_AA)


def draw_ball(frame, ball):
    if ball.state == IDLE:
        return
    r, (x, y) = ball.r, ball.pos.astype(int)
    # тень и след — полупрозрачные
    layer = frame.copy()
    cv2.ellipse(layer, (int(x), int(ball.floor)), (r, r // 4), 0, 0, 360, BLACK, -1)
    for i, p in enumerate(ball.trail):
        cv2.circle(layer, (int(p[0]), int(p[1])), r * (i + 1) // 20, WHITE, -1, cv2.LINE_AA)
    cv2.addWeighted(layer, 0.35, frame, 0.65, 0, frame)
    # картинка мяча: повернуть, сжать до радиуса r и вставить с учётом краёв кадра
    c, size = BALL.shape[0] / 2, 2 * r
    m = cv2.getRotationMatrix2D((c, c), -ball.spin, r / c)
    m[:, 2] += r - c
    pic = cv2.warpAffine(BALL, m, (size, size))
    x0, y0 = x - r, y - r
    roi = frame[max(y0, 0):max(y0 + size, 0), max(x0, 0):max(x0 + size, 0)]
    pic = pic[max(-y0, 0):, max(-x0, 0):][:roi.shape[0], :roi.shape[1]]
    alpha = pic[..., 3:] / 255
    roi[:] = pic[..., :3] * alpha + roi * (1 - alpha)
    if ball.state == HELD:
        cv2.circle(frame, (int(x), int(y)), r + 5, (0, 160, 255), 3, cv2.LINE_AA)


def draw_referee(frame, x, floor, gesture, side):
    """Рефери у сетки: ноги, полосатая майка, голова и руки с жестом."""
    h = frame.shape[0]
    hip, neck, half = int(floor - 0.13 * h), int(floor - 0.25 * h), int(0.03 * h)
    for s in (-1, 1):
        cv2.line(frame, (x + s * half // 2, hip), (x + s * half, int(floor)), GRAY, 9, cv2.LINE_AA)
    cv2.rectangle(frame, (x - half, neck), (x + half, hip), WHITE, -1)
    for sx in range(x - half + 5, x + half, 9):
        cv2.line(frame, (sx, neck), (sx, hip), BLACK, 3)
    cv2.circle(frame, (x, neck - half), int(0.8 * half), SKIN, -1, cv2.LINE_AA)
    for s in (-1, 1):
        active = gesture == "out" or s == (1 if side else -1)
        elbow, hand = ARMS[gesture] if active else ARM_DOWN
        points = [(x + s * half, neck)] + [(int(x + s * (half + dx * h)), int(neck + dy * h))
                                           for dx, dy in (elbow, hand)]
        cv2.polylines(frame, [np.array(points)], False, SKIN, 9, cv2.LINE_AA)


def draw_court(frame, game):
    """Пол, линии аута, сетка и рефери."""
    h, w = frame.shape[:2]
    x, top, half, floor = int(game.net_x), int(game.net_top), int(game.net_w), int(game.ball.floor)
    cv2.line(frame, (0, floor), (w, floor), WHITE, 3)
    for edge, label_x in ((4, 40), (w - 5, w - 40)):   # выше сетки за краем — аут
        cv2.line(frame, (edge, 0), (edge, top), RED, 8)
        text(frame, "OUT", label_x, top - 20, 0.7, RED)
    cv2.rectangle(frame, (x - half, top), (x + half, floor), GRAY, -1)
    for y in range(top, floor, 14):
        cv2.line(frame, (x - half, y), (x + half, y), (200, 200, 200), 1)
    cv2.rectangle(frame, (x - half - 3, top - 6), (x + half + 3, top + 6), WHITE, -1)
    draw_referee(frame, x, floor, *game.gesture)


def draw_info(frame, game):
    """Счёт сверху и подсказки."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (int(0.33 * w), 10), (int(0.67 * w), 80), GRAY, -1)
    text(frame, ":", w / 2, 42, 1.5)
    for p, s in zip(game.players, (-1, 1)):
        text(frame, str(game.score[p.index]), w / 2 + s * 0.05 * w, 45, 1.5)
        text(frame, p.label, w / 2 + s * 0.12 * w, 45, 0.9, p.color)
        if p.index == game.server:                     # жёлтая точка у подающего
            cv2.circle(frame, (int(w / 2 + s * 0.155 * w), 45), 9, YELLOW, -1, cv2.LINE_AA)
    text(frame, f"first to {TARGET}", w / 2, 98, 0.6)

    if game.finished:
        winner = game.players[game.server]             # последнее очко взял победитель
        text(frame, f"{winner.label} WINS!", w / 2, 0.28 * h, 3, winner.color)
    elif game.since_end < PAUSE:
        text(frame, game.result + "!", w / 2, 0.20 * h, 1.6, YELLOW)
    elif game.phase == "wait":
        if game.ready:
            text(frame, str(math.ceil(COUNTDOWN - game.ready)), w / 2, 0.30 * h, 4, YELLOW)
        for p, x in zip(game.players, (0.25 * w, 0.75 * w)):
            ok = game.raised(p)
            text(frame, "READY" if ok else "raise hands above the net", x, 0.20 * h, 0.8,
                 GREEN if ok else RED)
