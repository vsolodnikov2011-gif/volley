"""Звуки: готовые .wav из папки sounds/, играет winsound (стандартная библиотека).

touch — стук мяча, whistle — свисток, applause — свисток и аплодисменты,
victory — двойной свисток и долгие аплодисменты.
Одновременно звучит один звук: новый обрывает старый.
"""
import os
import winsound

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sounds")


def play(name):
    winsound.PlaySound(os.path.join(FOLDER, name + ".wav"),
                       winsound.SND_FILENAME | winsound.SND_ASYNC)  # ASYNC — игра не ждёт
