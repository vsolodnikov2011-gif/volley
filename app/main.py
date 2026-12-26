"""Волейбол 1 на 1 перед веб-камерой. Запуск из папки проекта: py -3.12 app/main.py

Кадр камеры -> кисти (tracking) -> игроки (player, geometry) -> мяч и правила
(ball, game) -> рисование (draw, menu) и звуки (sounds). Выход: Q или крестик.
"""
import time

import cv2

from ball import Ball
from camera import open_camera
from draw import WHITE, YELLOW, draw_ball, draw_court, draw_info, text
from game import Game
from geometry import INDEX_TIP
from menu import Button
from player import Player, split_hands
from tracking import HandTracker

W, H = 1280, 960     # окно игры (кадр камеры 640x480 растягивается)
HANDS_FRESH = 0.25   # с: если результат старше, считаем, что рук не видно
WINDOW = "volley"

cap = open_camera()
tracker = HandTracker(W, H)
tracker.start()
players = [Player(0), Player(1)]
play_button = Button("PLAY", 0.32 * W, 0.55 * H, 0.28 * W, 0.14 * H)
quit_button = Button("QUIT", 0.68 * W, 0.55 * H, 0.28 * W, 0.14 * H)
game = None          # None — стартовый экран
hands, t_hands = [], 0.0
t_prev = time.perf_counter()
cv2.namedWindow(WINDOW)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    now = time.perf_counter()
    dt = min(now - t_prev, 0.1)  # чтобы мяч не прыгал при подвисании
    t_prev = now

    # --- руки ---
    frame = cv2.flip(frame, 1)   # как в зеркале
    tracker.job = (cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), now)
    result, t = tracker.result
    if t != t_hands:             # пришёл новый результат
        hands, t_hands = result, t
        for player, found in zip(players, split_hands(hands, W / 2)):
            player.update(found, t)
    elif now - t_hands > HANDS_FRESH:
        hands = []
        for player in players:
            player.hands = None

    # --- игра ---
    frame = cv2.resize(frame, (W, H))
    frame = cv2.convertScaleAbs(frame, alpha=min(max(110 / (frame.mean() + 1), 1), 2))  # светлее
    if game:
        game.update(dt)
        draw_court(frame, game)
        for player in players:
            player.draw(frame)
        draw_ball(frame, game.ball)
        draw_info(frame, game)
    else:
        frame //= 2              # стартовый экран: затемнённая камера
        text(frame, "VOLLEY 1 VS 1", W / 2, 0.22 * H, 2.4, YELLOW)
        text(frame, "hold your index finger on a button", W / 2, 0.36 * H, 0.9)

    # --- кнопки: до матча и после него ---
    if not game or game.finished:
        fingers = [p[INDEX_TIP][:2] for p in hands]
        play_button.draw(frame)
        quit_button.draw(frame)
        for x, y in fingers:
            cv2.circle(frame, (int(x), int(y)), 14, WHITE, 3, cv2.LINE_AA)
        if play_button.update(dt, fingers):
            game = Game(W, H, players, Ball(W, H))
        if quit_button.update(dt, fingers):
            break

    cv2.imshow(WINDOW, frame)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 0xE9) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        break                    # 0xE9 — та же клавиша в русской раскладке (й)

cap.release()
cv2.destroyAllWindows()
