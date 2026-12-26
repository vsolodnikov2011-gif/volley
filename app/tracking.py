"""Распознавание кистей (MediaPipe) в отдельном потоке.

Поиск кистей занимает 25-45 мс. Поток берёт самый свежий кадр, а игра не ждёт
и использует последний готовый результат.
"""
import threading
import time

import mediapipe as mp
import numpy as np

from geometry import WRIST, length

RECENT = 0.6     # с: пропавшую кисть ищем заново, если она была видна недавно
GHOST_MAX = 0.4  # с: сколько можно достраивать пропавшую кисть


class HandTracker(threading.Thread):
    def __init__(self, w, h):
        super().__init__(daemon=True)
        self.scale = np.array([w, h, w])  # из долей кадра в пиксели
        self.job = None                   # (кадр, время)
        self.result = ([], 0.0)           # (кисти — массивы 21x3, время кадра)

    def run(self):
        args = dict(max_num_hands=4, model_complexity=0, min_detection_confidence=0.4)
        tracker = mp.solutions.hands.Hands(min_tracking_confidence=0.2, **args)
        detector = mp.solutions.hands.Hands(static_image_mode=True, **args)
        expect, expect_t = 0, 0.0         # сколько кистей было видно и когда
        while True:
            job, self.job = self.job, None
            if job is None:
                time.sleep(0.002)
                continue
            rgb, t = job
            hands = tracker.process(rgb).multi_hand_landmarks or []
            # Кисть потерялась — сразу ищем с нуля на том же кадре.
            if len(hands) < expect and t - expect_t < RECENT:
                hands = max(hands, detector.process(rgb).multi_hand_landmarks or [], key=len)
            if len(hands) >= expect or t - expect_t >= RECENT:
                expect, expect_t = len(hands), t
            self.result = ([np.array([[p.x, p.y, p.z] for p in hand.landmark]) * self.scale
                            for hand in hands], t)


class HandPair:
    """Две кисти игрока. Если видна только одна, вторая сдвигается так же, как
    видимая: при передаче руки движутся вместе."""

    def __init__(self):
        self.hands = None          # [левая, правая]
        self.seen = [0.0, 0.0]     # когда каждая была видна

    def update(self, found, t):
        """found — 0-2 кисти. Возвращает (левая, правая) или None."""
        if len(found) == 2:
            self.hands = sorted(found, key=lambda p: p[WRIST][0])
            self.seen = [t, t]
            return self.hands
        if len(found) == 1 and self.hands:
            dist = [length(found[0][WRIST] - old[WRIST]) for old in self.hands]
            i = dist.index(min(dist))  # какая видна
            j = 1 - i                  # какая пропала
            if t - self.seen[j] <= GHOST_MAX:
                shift = (found[0][WRIST] - self.hands[i][WRIST]) * [1, 1, 0]
                self.hands[j] = self.hands[j] + shift
                self.hands[i], self.seen[i] = found[0], t
                return self.hands
        return None
