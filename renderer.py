"""Presentation only. Coordinates in the simulation are (row, column)."""
import math
from functools import lru_cache

import pygame as pg

from config import ACTIONS, DIRECTIONS
from sprites import box, flame, stripe, tile, vehicle

BASE = (1280, 720)
INK, PANEL, LINE = "#0b121e", "#121e2d", "#29394b"
WHITE, MUTED, ORANGE, BLUE = "#f1f6fa", "#a6b9cd", "#ff8846", "#46d9ff"


@lru_cache(None)
def font(size, bold):
    return pg.font.SysFont("segoeui", size, bold=bold)


def label(s, value, x, y, size=16, color=WHITE, right=False, bold=True):
    img = font(size, bold).render(str(value), True, color)
    s.blit(img, (x-img.get_width() if right else x, y))


@lru_cache(None)
def light(radius, color):
    s = pg.Surface((radius*2, radius*2))
    for r in range(radius, 0, -1):
        pg.draw.circle(s, tuple(round(v*(1-r/radius)**2) for v in color),
                       (radius, radius), r)
    return s


def background(env):
    h, w = env.grid.shape
    ox, oy = (600-40*w)//2, (600-40*h)//2
    s = pg.Surface((600, 600))
    s.fill(INK)
    for r, row in enumerate(env.grid):
        for c, key in enumerate(row):
            x, y = ox+c*40, oy+r*40
            kind = key if key in "#CW" else "."
            s.blit(tile(kind, (r*3+c*7+r*c)%3), (x, y))
            if kind == ".":
                if r and env.grid[r-1, c] in "#C":
                    box(s, "#2d3946", x, y, 40, 5)
                if c and env.grid[r, c-1] in "#C":
                    box(s, "#354456", x, y, 4, 40)
    return s


def utility_bay(s, x):
    # Decorative service equipment beyond the playable boundary.
    box(s, "#101a26", x, 74, 126, 600)
    for y in (79, 285, 491):
        box(s, "#233141", x+10, y, 104, 174)
        box(s, "#101b28", x+15, y+6, 94, 160)
        for dx in (25, 49, 74):
            box(s, "#344557", x+dx, y+8, 17, 156)
            box(s, "#556574", x+dx+2, y+8, 4, 156)
            for dy in (18, 137):
                box(s, "#243240", x+dx-3, y+dy, 23, 9)
        pg.draw.circle(s, "#0d1622", (x+60, y+78), 42)
        pg.draw.circle(s, "#334556", (x+60, y+78), 37, 3)
        for i in range(8):
            a = i*math.pi/4
            pg.draw.line(s, "#2b3b4b", (x+60, y+78),
                         (x+60+31*math.cos(a), y+78+31*math.sin(a)), 10)
        pg.draw.circle(s, "#566574", (x+60, y+78), 10)
        stripe(s, x+16, y+168, 93)


class Viewer:
    def __init__(self, size=BASE):
        pg.display.init()
        pg.font.init()
        self.window = pg.display.set_mode(size, pg.RESIZABLE)
        pg.display.set_caption("FIREBOT  /  Autonomous Firefighting Using DQN")
        self.s = pg.Surface(BASE)
        self.back = pg.Surface(BASE)
        self.back.fill(INK)
        utility_bay(self.back, 12)
        utility_bay(self.back, 746)
        self.key = None
        self.last = None
        self.speed = 4
        self.buttons = {}
        self.area = pg.Rect((0, 0), BASE).fit(self.window.get_rect())

    def button(self, name, x, y, width, selected=False):
        rect = pg.Rect(x, y, width, 32)
        self.buttons[name] = rect
        hover = rect.collidepoint(self.point(pg.mouse.get_pos()))
        pg.draw.rect(self.s, ORANGE if selected or hover else LINE, rect, border_radius=5)
        img = font(14, True).render(name, True, INK if selected or hover else WHITE)
        self.s.blit(img, img.get_rect(center=rect.center))

    def point(self, p):
        return ((p[0]-self.area.x)*1280/max(1, self.area.w),
                (p[1]-self.area.y)*720/max(1, self.area.h))

    def present(self):
        self.area = pg.Rect((0, 0), BASE).fit(self.window.get_rect())
        self.window.fill("#070b11")
        img = self.s if self.area.size == BASE else pg.transform.smoothscale(self.s, self.area.size)
        self.window.blit(img, self.area)
        pg.display.flip()

    def board(self, env, now):
        if self.key != (env.name, env.split):
            self.key = (env.name, env.split)
            self.base = background(env)
            self.last = None
        h, w = env.grid.shape

        def center(pos):
            r, c = pos
            return (320+40*c-20*w, 320+40*r-20*h)

        if self.last != (id(env), env.steps):
            reset = self.last is None or self.last[0] != id(env) or not env.steps
            self.origin = env.robot if reset else self.dest
            self.dest = env.robot
            self.last = (id(env), env.steps)
            self.changed = now
            self.from_angle = 90 if reset else self.angle
            self.angle = self.from_angle
            if env.action in range(4):
                self.angle = (0, 180, 270, 90)[env.action]
            elif env.target:
                diff = tuple(a-b for a, b in zip(env.target, env.robot))
                self.angle = (0, 180, 270, 90)[DIRECTIONS.index(diff)]
        s = self.base.copy()
        for p in env.burnt:
            pg.draw.circle(s, "#292d36", center(p), 15)
            pg.draw.circle(s, "#202631", center(p), 10)
        for p in env.stations:
            x, y = center(p)
            radius = 44 + round(5*math.sin(now/300))
            s.blit(light(radius, (0, 90, 170)), (x-radius, y-radius), special_flags=pg.BLEND_ADD)
        for p, strength in env.fires.items():
            x, y = center(p)
            phase = now//85 + x//40 + y//20
            s.blit(light(48, (185, 58, 3)), (x-48, y-48), special_flags=pg.BLEND_ADD)
            for j in range(4):
                rise = (phase+6*j)%24
                dx = round(6*math.sin(rise/4+j))
                pg.draw.circle(s, "#69747d" if j%2 else "#525869",
                               (x+dx, y-15-rise), 3+rise//6)
                box(s, "#ffba41", x-dx*2, y-8-rise, 2, 3)
            img = flame(strength, phase%8)
            s.blit(img, img.get_rect(midbottom=(x, y+17)))
            for i in range(strength):
                box(s, "#ffde79", x-3*strength+i*6, y+17, 4, 2)
        t = min(1, (now-self.changed)/min(150, 900/self.speed))
        x, y = [round(a+(b-a)*t) for a, b in zip(center(self.origin), center(self.dest))]
        turn = (self.angle-self.from_angle+180)%360-180
        img = vehicle(round((self.from_angle+t*turn)/10)*10%360)
        s.blit(img, img.get_rect(center=(x, y)))
        if env.action == 4 and env.event != "empty" and now-self.changed < 280:
            angle = math.radians(self.angle)
            for j in range(26):
                a = angle+math.sin(j*97)*0.24
                d = 16+(now//6+j*3)%27
                pg.draw.circle(s, BLUE if j%3 else WHITE,
                               (x+round(d*math.sin(a)), y-round(d*math.cos(a))), 2)
        # Preserve square cells on every map.
        crop = s.subsurface(((600-40*w)//2, (600-40*h)//2, 40*w, 40*h))
        area = crop.get_rect().fit(pg.Rect(142, 74, 600, 600))
        self.s.blit(pg.transform.scale(crop, area.size), area)

    def draw(self, env, mode="Manual", paused=False, q=None, stats=None):
        stats = stats or {}
        s = self.s
        s.blit(self.back, (0, 0))
        self.buttons.clear()
        box(s, PANEL, 0, 0, 1280, 62)
        s.blit(flame(3, pg.time.get_ticks()//100%8), (14, 4))
        label(s, "FIREBOT", 63, 7, 31)
        label(s, "Autonomous Firefighting Using DQN", 226, 19, 16, MUTED)
        self.button("Resume" if paused else "Pause", 887, 15, 94, paused)
        if mode != "Training":
            self.button("Restart", 992, 15, 94)
        self.button("Menu" if mode != "Training" else "Stop & save", 1097, 15, 159)
        self.board(env, pg.time.get_ticks())
        box(s, PANEL, 887, 74, 378, 630)
        label(s, mode.upper(), 909, 86, 16, ORANGE)
        status = "Paused" if paused else env.reason.replace("_", " ").title()
        label(s, status, 1240, 86, 16, BLUE, True)
        label(s, env.name.title(), 908, 110, 26)
        label(s, env.difficulty.upper(), 1240, 119, 14, MUTED, True)
        label(s, "WATER TANK", 909, 163, 14, MUTED)
        label(s, f"{env.water} / {env.rules.capacity}", 1240, 157, 20, BLUE, True)
        for i in range(env.rules.capacity):
            width = 332/env.rules.capacity
            box(s, BLUE if i < env.water else LINE, 909+i*width, 190, width-3, 12)
        rows = [("Active fires", len(env.fires)), ("Extinguished", env.out),
                ("Mission steps", f"{env.steps} / {env.rules.deadline}"),
                ("Fire damage", env.damage), ("Total reward", f"{env.total:+.2f}"),
                ("Last action", ACTIONS[env.action] if env.action is not None else "--")]
        for i, (key, value) in enumerate(rows):
            label(s, key, 909, 218+i*30, 16, MUTED, bold=False)
            label(s, value, 1240, 218+i*30, 16, WHITE, True)
        box(s, LINE, 909, 406, 332, 1)
        if mode == "Manual":
            label(s, "OPERATOR CONTROLS", 909, 424, 14, ORANGE)
            for i, (a, b) in enumerate([("W A S D", "Move  /  arrow keys"), ("SPACE", "Spray adjacent fire"),
                                         ("P   /   R", "Pause  /  restart"), ("ESC", "Return to menu")]):
                label(s, a, 910, 460+34*i, 15)
                label(s, b, 1020, 460+34*i, 15, MUTED)
            label(s, "Drive onto the blue drop to refill.", 909, 611, 16, BLUE)
            label(s, "One key press advances one step.", 909, 641, 15, MUTED)
        else:
            label(s, "Q-VALUES   /   LAST DECISION", 909, 418, 14, ORANGE)
            if q is not None:
                scale = max(0.001, max(abs(float(v)) for v in q))
                for i, value in enumerate(q):
                    y = 450+25*i
                    color = ORANGE if i == env.action else BLUE
                    label(s, ACTIONS[i], 909, y, 14, color)
                    length = int(87*float(value)/scale)
                    box(s, LINE, 980, y+6, 177, 7)
                    box(s, color, 1068+min(length, 0), y+6, abs(length), 7)
                    box(s, WHITE, 1068, y+4, 1, 11)
                    label(s, f"{value:+.2f}", 1240, y, 14, color, True)
            label(s, stats.get("title", ""), 909, 583, 15)
            label(s, stats.get("detail", ""), 909, 610, 15, MUTED)
            self.button("-", 909, 651, 52)
            label(s, f"{self.speed} steps/s", 1010, 655, 16)
            self.button("+", 1187, 651, 52)
        label(s, "FIELD LOG", 20, 685, 14, ORANGE)
        label(s, env.event.replace("_", " ").upper(), 123, 685, 14)
        label(s, f"Water used   {env.used}      Refills   {env.refills}      New fires   {env.ignitions}",
              863, 685, 14, MUTED, True)
        if paused or env.reason != "running":
            pg.draw.rect(s, INK, (246, 335, 396, 68), border_radius=10)
            img = font(24, True).render(status.upper(), True, WHITE)
            s.blit(img, img.get_rect(center=(444, 369)))
        self.present()
        return s

    def close(self):
        pg.display.quit()
