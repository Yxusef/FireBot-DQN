"""Original pixel art. Run python sprites.py to export the cached sprite sheet."""
import math
from functools import lru_cache
import pygame as pg


def box(s, color, x, y, w, h):
    pg.draw.rect(s, color, (x, y, w, h))


def stripe(s, x, y, width):
    box(s, "#252931", x, y, width, 5)
    for i in range(x, x + width - 7, 9):
        pg.draw.polygon(s, "#f1b64a", [(i, y+4), (i+4, y), (i+7, y), (i+3, y+4)])


@lru_cache(None)
def tile(kind, variant=0):
    s = pg.Surface((40, 40))
    s.fill("#232e39")
    box(s, "#637180", 1, 1, 39, 39)
    box(s, ("#495764", "#4d5b68", "#485662")[variant], 2, 2, 38, 38)
    for x in (4, 35):
        for y in (4, 35):
            box(s, "#35414d", x, y, 2, 2)
    for i in range(6):
        box(s, "#52616f", 6+(i*19+variant*5)%23, 7+(i*11)%27, 3, 1)
    if kind == "#":
        s.fill("#121d28")
        box(s, "#344452", 1, 5, 38, 33)
        box(s, "#8395a4", 1, 1, 38, 30)
        box(s, "#5a6d80", 1, 4, 38, 26)
        box(s, "#405164", 4, 6, 32, 21)
        box(s, "#53657a", 5, 8, 31, 19)
        for x in (4, 34):
            box(s, "#a0aeb8", x, 4, 2, 2)
            box(s, "#253543", x, 24, 2, 2)
        if variant == 1:
            for y in range(11, 24, 4):
                box(s, "#243446", 10, y, 20, 2)
        elif variant == 2:
            stripe(s, 3, 31, 35)
    if kind == "C":
        box(s, "#252630", 2, 4, 38, 36)
        box(s, "#623e2b", 2, 1, 36, 36)
        for i in range(5):
            box(s, "#a5693b" if i%2 else "#ba7c46", 5+i*6, 4, 5, 28)
        for a, b in [((6, 6), (32, 30)), ((6, 30), (32, 6))]:
            pg.draw.line(s, "#754327", a, b, 6)
            pg.draw.line(s, "#e3a35b", a, b, 4)
        pg.draw.rect(s, "#edb470", (4, 3, 32, 31), 3)
        for x in (4, 31):
            for y in (4, 29):
                box(s, "#493831", x, y, 4, 4)
    if kind == "W":
        box(s, "#092e57", 1, 1, 39, 39)
        pg.draw.rect(s, "#41d8ff", (3, 3, 35, 35), 2, 5)
        pg.draw.circle(s, "#1b649a", (20, 21), 13)
        pg.draw.polygon(s, "#86f3ff", [(20, 8), (13, 22), (27, 22)])
        pg.draw.circle(s, "#86f3ff", (20, 22), 7)
        box(s, "#ffffff", 15, 21, 3, 4)
    return s


@lru_cache(None)
def vehicle(angle):
    s = pg.Surface((48, 48), pg.SRCALPHA)
    pg.draw.ellipse(s, (10, 18, 28, 160), (4, 10, 41, 36))
    for x in (5, 33):
        box(s, "#0b1119", x, 6, 10, 36)
        for y in range(8, 40, 5):
            box(s, "#455464", x+1, y, 8, 3)
            box(s, "#879db3", x+1, y, 8, 1)
    box(s, "#6d1820", 12, 6, 24, 34)
    box(s, "#f44132", 13, 6, 22, 30)
    box(s, "#ff9281", 14, 6, 20, 2)
    for x in (14, 30):
        box(s, "#fff4ac", x, 8, 4, 4)
        box(s, "#ffb633", x, 33, 4, 3)
    box(s, "#25323c", 15, 25, 18, 9)
    box(s, "#37b7ee", 16, 26, 16, 6)
    box(s, "#a1f8ff", 16, 26, 16, 2)
    for x in (18, 28):
        box(s, "#364559", x, 26, 2, 6)
    pg.draw.circle(s, "#551824", (24, 18), 9)
    pg.draw.circle(s, "#ff7258", (24, 17), 7)
    box(s, "#172331", 20, 1, 8, 18)
    box(s, "#c9d9e6", 22, 1, 4, 16)
    box(s, "#48657e", 19, 1, 10, 5)
    box(s, "#99eaff", 20, 1, 8, 2)
    return pg.transform.rotate(s, -angle)


@lru_cache(None)
def flame(level, frame):
    s = pg.Surface((24, 28), pg.SRCALPHA)
    for i, color in enumerate(("#ff4924", "#ff8d17", "#ffda36", "#fff6a0")):
        y = 9 - 2*level + 4*i
        sway = round(2 * math.sin(frame * 0.8 + i))
        w = 10 - 2*i
        pg.draw.polygon(s, color, [(12+sway, y), (15, y+6), (12+w, y+4),
                                  (12+w, 21), (12+w//2, 25), (12, 26),
                                  (12-w//2, 25), (12-w, 21), (12-w, y+3),
                                  (10, y+7)])
    size = 23 + 6*level
    return pg.transform.scale(s, (size, size+6))


if __name__ == "__main__":
    from pathlib import Path
    sheet = pg.Surface((384, 256), pg.SRCALPHA)
    for i, key in enumerate(".#CW"):
        sheet.blit(tile(key), (i*48, 0))
    for i in range(8):
        sheet.blit(vehicle(i*45), (i*48, 48))
        for level in range(1, 4):
            sheet.blit(flame(level, i), (i*48, 48+level*52))
    Path("assets").mkdir(exist_ok=True)
    pg.image.save(sheet, "assets/sprites.png")
