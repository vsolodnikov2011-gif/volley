"""Камера: 640x480 и автонастройка выдержки при запуске.

Длинная выдержка смазывает быстрые руки, и MediaPipe их теряет. Поэтому берём
самую короткую выдержку, при которой кадр ещё достаточно яркий.
"""
import cv2

BRIGHT_ENOUGH = 70  # средняя яркость кадра (0..255), которой хватает MediaPipe
# (выдержка, усиление) от коротких к длинным. Выдержка — степень двойки: -10 = 1/1024 с.
STEPS = [(-11, 48), (-10, 48), (-9, 48), (-8, 48), (-7, 48), (-9, 96), (-8, 96), (-7, 96)]


def open_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # сжатие: больше кадров/с
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # не копить старые кадры
    if not cap.read()[0]:
        raise RuntimeError("Camera not found or busy")
    tune_exposure(cap)
    return cap


def tune_exposure(cap):
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # ручной режим
    for exposure, gain in STEPS:
        cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        cap.set(cv2.CAP_PROP_GAIN, gain)
        for _ in range(8):  # камера применяет настройку не сразу
            ok, frame = cap.read()
        if ok and frame.mean() >= BRIGHT_ENOUGH:
            print(f"camera: exposure 1/{2 ** -exposure} s, gain {gain}")
            return
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)  # темно: пусть камера настраивается сама
    print("camera: room is dark, auto exposure")
