"""Кнопки, которые нажимаются пальцем: подержать указательный над кнопкой."""
import cv2

from draw import GRAY, WHITE, YELLOW, text

HOLD = 1.2  # с: сколько держать палец


class Button:
    def __init__(self, label, x, y, w, h):
        self.label = label
        self.box = (int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2))
        self.held = 0.0  # сколько секунд палец уже над кнопкой

    def update(self, dt, fingers):
        """fingers — кончики указательных пальцев. True — кнопка нажата."""
        x0, y0, x1, y1 = self.box
        over = any(x0 <= x <= x1 and y0 <= y <= y1 for x, y in fingers)
        self.held = self.held + dt if over else 0.0
        if self.held >= HOLD:
            self.held = 0.0
            return True
        return False

    def draw(self, frame):
        x0, y0, x1, y1 = self.box
        cv2.rectangle(frame, (x0, y0), (x1, y1), GRAY, -1)
        cv2.rectangle(frame, (x0, y1 - 12), (int(x0 + (x1 - x0) * self.held / HOLD), y1),
                      YELLOW, -1)  # полоска: сколько уже держат
        cv2.rectangle(frame, (x0, y0), (x1, y1), YELLOW if self.held else WHITE, 3)
        text(frame, self.label, (x0 + x1) / 2, (y0 + y1) / 2 - 5, 1.4)
