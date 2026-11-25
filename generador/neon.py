"""Escenas neón 'satisfying' para móvil (1080x1920, 60 fps). Solo animación, sin textos.

Escenas (una por día de la semana) y la regla que hace que una bola se duplique:
  anillos     anillos que giran con un hueco; la bola escapa y cada anillo se rompe.
  elipse      cada vez que una bola pasa por un foco, se divide en dos.
  flor        cada punto de la flor divide la bola; simetría exacta (caleidoscopio).
  aplastador  martillos/pistones/biela golpean la pared; la bola aplastada revienta en dos.
  jaula       cada bote levanta un pincho de la jaula y parte la bola en dos más pequeñas.
  arcos       si una bola toca un tramo brillante de la pared, se divide y toma su color.
  choques     cada vez que dos bolas chocan entre ellas, se duplican.

La duración la marca la propia simulación: si acaba antes, el vídeo es más corto.

  python neon.py --escena flor --variante 6 --semilla 3 --salida prueba.mp4
"""
import argparse
import colorsys
import math
import os
import subprocess
import tempfile

import cv2
import numpy as np
from numba import njit

from motor import SR, Sonido

W, H, FPS = 1080, 1920, 60
CX, CY = 540.0, 960.0
SUB = 6
MAXN = 1500
M = 4096
TH = np.linspace(-np.pi, np.pi, M, endpoint=False)
S4 = 16  # subpíxel para cv2 (shift=4)


# ============================================================================ física
@njit(cache=True)
def r_polar(tab, th):
    f = (th + math.pi) / (2.0 * math.pi) * M
    i = int(math.floor(f))
    t = f - i
    return tab[i % M] * (1.0 - t) + tab[(i + 1) % M] * t


@njit(cache=True)
def paso(x, y, vx, vy, rb, n, dt, gx, gy, tab, usar_tab, e_pared, v_min, fisico,
         segs, segs_prev, grosor, anillos, colis, e_bola, hp, ho, hb, pares, npar):
    for i in range(n):
        vx[i] += gx * dt
        vy[i] += gy * dt
        x[i] += vx[i] * dt
        y[i] += vy[i] * dt

    # bola-bola (pocas bolas: fuerza bruta). 2 pasadas: las bolas apretadas no se montan unas sobre otras
    for _it in range(2 if colis else 0):
        for i in range(n):
            for j in range(i + 1, n):
                dx = x[j] - x[i]
                dy = y[j] - y[i]
                md = rb[i] + rb[j]
                d2 = dx * dx + dy * dy
                if d2 < md * md and d2 > 1e-9:
                    d = math.sqrt(d2)
                    nx = dx / d
                    ny = dy / d
                    mi = rb[i] * rb[i]
                    mj = rb[j] * rb[j]
                    ov = md - d
                    x[i] -= nx * ov * mj / (mi + mj)
                    y[i] -= ny * ov * mj / (mi + mj)
                    x[j] += nx * ov * mi / (mi + mj)
                    y[j] += ny * ov * mi / (mi + mj)
                    rv = (vx[j] - vx[i]) * nx + (vy[j] - vy[i]) * ny
                    if rv < -40.0:
                        hb[i] += 1
                        hb[j] += 1
                        kp = npar[0]
                        if kp < pares.shape[0]:
                            pares[kp, 0] = i
                            pares[kp, 1] = j
                            npar[0] = kp + 1
                    if rv < 0.0:
                        imp = -(1.0 + e_bola) * rv / (1.0 / mi + 1.0 / mj)
                        vx[i] -= imp / mi * nx
                        vy[i] -= imp / mi * ny
                        vx[j] += imp / mj * nx
                        vy[j] += imp / mj * ny

    # obstáculos (segmentos que se mueven)
    for k in range(segs.shape[0]):
        ax = segs[k, 0]; ay = segs[k, 1]; bx = segs[k, 2]; by = segs[k, 3]
        pax = segs_prev[k, 0]; pay = segs_prev[k, 1]; pbx = segs_prev[k, 2]; pby = segs_prev[k, 3]
        abx = bx - ax
        aby = by - ay
        L2 = abx * abx + aby * aby + 1e-9
        for i in range(n):
            t = ((x[i] - ax) * abx + (y[i] - ay) * aby) / L2
            t = min(max(t, 0.0), 1.0)
            px = ax + t * abx
            py = ay + t * aby
            dx = x[i] - px
            dy = y[i] - py
            md = (rb[i] if fisico else 0.0) + grosor[k]
            d2 = dx * dx + dy * dy
            if d2 < md * md:
                d = math.sqrt(d2) + 1e-9
                nx = dx / d
                ny = dy / d
                x[i] = px + nx * md
                y[i] = py + ny * md
                qx = pax + t * (pbx - pax)
                qy = pay + t * (pby - pay)
                svx = (px - qx) / dt
                svy = (py - qy) / dt
                rvn = (vx[i] - svx) * nx + (vy[i] - svy) * ny
                if rvn < 0.0:
                    vx[i] -= (1.0 + e_pared) * rvn * nx
                    vy[i] -= (1.0 + e_pared) * rvn * ny
                    if -rvn > 80.0:
                        ho[i] += 1

    # anillos con hueco
    for k in range(anillos.shape[0]):
        if anillos[k, 3] < 0.5:
            continue
        Rk = anillos[k, 0]
        ga = anillos[k, 1]
        gh = anillos[k, 2]
        for i in range(n):
            dx = x[i] - CX
            dy = y[i] - CY
            d = math.sqrt(dx * dx + dy * dy) + 1e-9
            if abs(d - Rk) > rb[i] + 3.0:
                continue
            a = math.atan2(dy, dx)
            da = abs((a - ga + math.pi) % (2.0 * math.pi) - math.pi)
            if da < gh - rb[i] / Rk:
                continue
            nx = dx / d
            ny = dy / d
            vn = vx[i] * nx + vy[i] * ny
            if d < Rk:
                x[i] = CX + nx * (Rk - rb[i] - 3.0)
                y[i] = CY + ny * (Rk - rb[i] - 3.0)
                if vn > 0.0:
                    vx[i] -= (1.0 + e_pared) * vn * nx
                    vy[i] -= (1.0 + e_pared) * vn * ny
                    if vn > 80.0:
                        hp[i] += 1
            else:
                x[i] = CX + nx * (Rk + rb[i] + 3.0)
                y[i] = CY + ny * (Rk + rb[i] + 3.0)
                if vn < 0.0:
                    vx[i] -= (1.0 + e_pared) * vn * nx
                    vy[i] -= (1.0 + e_pared) * vn * ny

    # contenedor con forma polar r(θ): círculo, elipse, flor, jaula
    if usar_tab:
        h = 2.0 * (2.0 * math.pi / M)
        for i in range(n):
            dx = x[i] - CX
            dy = y[i] - CY
            d = math.sqrt(dx * dx + dy * dy) + 1e-9
            th = math.atan2(dy, dx)
            rr = r_polar(tab, th)
            lim = rr - (rb[i] if fisico else 0.0)
            if d > lim:
                dr = (r_polar(tab, th + h) - r_polar(tab, th - h)) / (2.0 * h)
                c = math.cos(th)
                s = math.sin(th)
                tx = dr * c - rr * s
                ty = dr * s + rr * c
                nx = ty
                ny = -tx
                nn = math.sqrt(nx * nx + ny * ny) + 1e-9
                nx /= nn
                ny /= nn
                if nx * c + ny * s < 0.0:
                    nx = -nx
                    ny = -ny
                x[i] = CX + c * lim
                y[i] = CY + s * lim
                vn = vx[i] * nx + vy[i] * ny
                if vn > 0.0:
                    vx[i] -= (1.0 + e_pared) * vn * nx
                    vy[i] -= (1.0 + e_pared) * vn * ny
                    sal = e_pared * vn
                    if sal < v_min:          # rebote mínimo: las bolas nunca se quedan quietas abajo
                        vx[i] -= (v_min - sal) * nx
                        vy[i] -= (v_min - sal) * ny
                    if vn > 80.0:
                        hp[i] += 1


# ============================================================================ dibujo
def p16(px, py):
    return (int(px * S4), int(py * S4))


def arcoiris(i, n, s=0.75, v=1.0, h0=0.0):
    r, g, b = colorsys.hsv_to_rgb((h0 + i / max(n, 1)) % 1.0, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


def escalar(c, f):
    return tuple(int(min(255, v * f)) for v in c)


def fondo(base):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt((xx - CX) ** 2 + ((yy - CY) * 0.8) ** 2) / 1100.0
    f = np.clip(1.15 - d, 0.35, 1.0)[..., None]
    return (np.array(base, np.float32)[None, None, :] * f).astype(np.uint8)


def componer(capa, bg, fuerza=1.0):
    small = cv2.resize(capa, (W // 4, H // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = cv2.GaussianBlur(small, (0, 0), 2.2) * 0.9 + cv2.GaussianBlur(small, (0, 0), 8.0) * 1.0
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    g8 = cv2.convertScaleAbs(g, alpha=fuerza)
    return cv2.add(cv2.add(bg, capa), g8)


def bola(capa, x, y, r, col):
    cv2.circle(capa, p16(x, y), max(int(r * S4), S4), col, -1, cv2.LINE_AA, 4)
    if r >= 5:
        cv2.circle(capa, p16(x - r * 0.3, y - r * 0.3), max(int(r * 0.35 * S4), S4),
                   escalar(col, 1.0) if sum(col) > 600 else tuple(min(255, v + 110) for v in col),
                   -1, cv2.LINE_AA, 4)


# ============================================================================ sonido
class Son(Sonido):
    def __init__(self, rng):
        super().__init__(150, rng)
        self.cuenta_frame = {}

    def nota_bola(self, t, idx, pan, amp=0.26):
        f = int(t * FPS)
        if self.cuenta_frame.get(f, 0) >= 4:
            return
        self.cuenta_frame[f] = self.cuenta_frame.get(f, 0) + 1
        notas = self._notas_acorde(t)
        self._sumar(t, self._marimba(notas[idx % len(notas)]), amp, pan)

    def pop_lim(self, t, pan, amp=0.35):
        f = int(t * FPS)
        clave = ("pop", f)
        if self.cuenta_frame.get(clave, 0) >= 2:
            return
        self.cuenta_frame[clave] = self.cuenta_frame.get(clave, 0) + 1
        self.pop(t, pan, amp)

    def romper(self, t, pan=0.0):
        self.rotura(t, pan, 0.55)

    def guardar_hasta(self, ruta, dur):
        k = int((dur + 0.3) * SR)
        self.L = self.L[:k]
        self.R = self.R[:k]
        self.guardar(ruta)


# ============================================================================ escenas
class Escena:
    gx = 0.0
    gy = 0.0
    e_pared = 1.0
    v_min = 0.0
    colis = False
    e_bola = 1.0
    fisico = True
    usar_tab = True
    estela = 8
    grosor_estela = 3
    t_max = 100.0
    fondo = (10, 10, 20)

    VARIANTES = [None]

    def __init__(self, rng, son, variante=None):
        self.rng, self.son = rng, son
        if variante is None:
            variante = self.VARIANTES[int(rng.integers(len(self.VARIANTES)))]
        self.variante = variante
        self.x = np.zeros(MAXN); self.y = np.zeros(MAXN)
        self.vx = np.zeros(MAXN); self.vy = np.zeros(MAXN)
        self.rb = np.zeros(MAXN); self.col = [None] * MAXN
        self.n = 0
        self.tab = np.full(M, 440.0)
        self.anillos = np.zeros((0, 4))
        self.seg = np.zeros((0, 4)); self.seg_prev = np.zeros((0, 4)); self.grosor = np.zeros(0)
        self.fin = None                     # instante en que termina el vídeo
        self.hist = None
        self.nacio = np.full(MAXN, -9.0)    # cuándo nació cada bola (para no duplicarla dos veces seguidas)
        self.gen = np.zeros(MAXN, np.int64) # generación: cada duplicación cambia el color
        self.chispas = []
        self.ondas = []

    def agregar(self, px, py, pvx, pvy, r, col, gen=0, t=-9.0):
        i = self.n
        if i >= MAXN:
            return
        self.x[i], self.y[i], self.vx[i], self.vy[i], self.rb[i] = px, py, pvx, pvy, r
        self.col[i] = col
        self.gen[i] = gen
        self.nacio[i] = t
        if self.hist is not None:
            self.hist[:, i, 0] = px
            self.hist[:, i, 1] = py
        self.n += 1

    def actualizar(self, ts, dt):
        pass

    def eventos(self, t, hp, ho):
        pass

    # ---- utilidades de duplicación
    def dividir(self, i, t, delta, col):
        """La bola i se parte en dos: misma posición, velocidades giradas ±delta, nuevo color."""
        vx, vy = self.vx[i], self.vy[i]
        c, s = math.cos(delta), math.sin(delta)
        self.vx[i], self.vy[i] = vx * c - vy * s, vx * s + vy * c
        self.col[i] = col
        self.gen[i] += 1
        self.nacio[i] = t
        self.agregar(self.x[i], self.y[i], vx * c + vy * s, -vx * s + vy * c, self.rb[i], col, self.gen[i], t)

    def dividir_lado(self, i, t, delta, col, r_nuevo=None):
        """Como dividir(), pero las dos bolas quedan una al lado de la otra (sin saltos bruscos)."""
        r = self.rb[i] if r_nuevo is None else r_nuevo
        v = math.hypot(self.vx[i], self.vy[i]) + 1e-9
        px, py = -self.vy[i] / v, self.vx[i] / v
        x0, y0 = self.x[i], self.y[i]
        self.dividir(i, t, delta, col)
        j = self.n - 1
        if j == i:
            return
        self.x[i], self.y[i] = x0 + px * r * 1.02, y0 + py * r * 1.02
        self.x[j], self.y[j] = x0 - px * r * 1.02, y0 - py * r * 1.02
        self.rb[j] = self.rb[i]
        if self.hist is not None:
            self.hist[:, i, 0], self.hist[:, i, 1] = self.x[i], self.y[i]
            self.hist[:, j, 0], self.hist[:, j, 1] = self.x[j], self.y[j]

    def cruces(self, puntos, radio, t, espera):
        """Bolas cuyo recorrido en el último fotograma pasa por alguno de los puntos."""
        n = self.n
        x0, y0 = self.hist[0, :n, 0], self.hist[0, :n, 1]
        x1, y1 = self.x[:n], self.y[:n]
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy + 1e-9
        libre = (t - self.nacio[:n]) > espera
        out = []
        for k, (px, py) in enumerate(puntos):
            u = np.clip(((px - x0) * dx + (py - y0) * dy) / L2, 0, 1)
            d = np.hypot(x0 + u * dx - px, y0 + u * dy - py)
            for i in np.flatnonzero((d < radio) & libre):
                out.append((int(i), k))
        return out

    def chispazo(self, x, y, col, k=14, t=0.0):
        for _ in range(k):
            a = self.rng.uniform(0, 2 * math.pi)
            v = self.rng.uniform(120, 420)
            self.chispas.append([x, y, math.cos(a) * v, math.sin(a) * v, 1.0, col])
        self.ondas.append([x, y, t, col])

    def dibujar_efectos(self, capa, t):
        dt = 1 / FPS
        for c in self.chispas:
            c[0] += c[2] * dt; c[1] += c[3] * dt; c[2] *= 0.96; c[3] *= 0.96; c[4] -= dt / 0.6
        self.chispas = [c for c in self.chispas if c[4] > 0]
        self.ondas = [o for o in self.ondas if t - o[2] < 0.35]
        for c in self.chispas:
            cv2.circle(capa, p16(c[0], c[1]), int(2.5 * S4), escalar(c[5], c[4]), -1, cv2.LINE_AA, 4)
        for o in self.ondas:
            u = (t - o[2]) / 0.35
            cv2.circle(capa, p16(o[0], o[1]), int((10 + 45 * u) * S4), escalar(o[3], 1 - u), 3, cv2.LINE_AA, 4)

    def dibujar_fondo(self, capa, t):
        pass

    def dibujar_encima(self, capa, t):
        pass

    def dibujar_bolas(self, capa, t):
        L = min(self.hist.shape[0], max(6, int(5000 / max(self.n, 1))))
        for i in range(self.n):
            c = self.col[i]
            for k in range(L - 1):
                f = (1.0 - k / L) * 0.75
                cv2.line(capa, p16(*self.hist[k, i]), p16(*self.hist[k + 1, i]), escalar(c, f),
                         self.grosor_estela, cv2.LINE_AA, 4)
        for i in range(self.n):
            bola(capa, self.x[i], self.y[i], self.rb[i], self.col[i])


# ---------------------------------------------------------------------------- anillos
PAL_ANILLOS = [
    [(60, 255, 140), (40, 220, 255)], [(255, 70, 200), (140, 90, 255)], [(255, 200, 60), (255, 70, 70)],
    [(80, 160, 255), (190, 90, 255)], [(60, 255, 200), (255, 240, 120)],
]


class Anillos(Escena):
    gy = 1100.0
    estela = 10
    t_max = 110.0
    VARIANTES = ["verde", "rosa", "fuego", "azul", "menta"]

    def __init__(self, rng, son, variante=None):
        super().__init__(rng, son, variante)
        self.usar_tab = False
        k = int(rng.integers(6, 11))
        self.radios = np.linspace(110, 450, k)
        p = PAL_ANILLOS[self.VARIANTES.index(self.variante)]
        self.cols_anillo = [tuple(int(p[0][c] + (p[1][c] - p[0][c]) * i / (k - 1)) for c in range(3))
                            for i in range(k)]
        self.vel = np.array([rng.uniform(0.7, 1.6) * (1 if i % 2 == 0 else -1) for i in range(k)])
        self.fase0 = rng.uniform(0, 2 * math.pi, k)
        self.anillos = np.zeros((k, 4))
        self.anillos[:, 0] = self.radios
        self.anillos[:, 2] = rng.uniform(0.38, 0.50)
        self.anillos[:, 3] = 1
        self.nivel = 0
        self.k = k
        self.fondo = (6, 10, 12) if p[0][1] > 200 else (12, 8, 18)
        self.frag = []                       # pedazos de anillos rotos
        self.agregar(CX + rng.uniform(-25, 25), CY - 20, rng.uniform(-260, 260), -150, 12, (255, 255, 255))

    def actualizar(self, ts, dt):
        self.anillos[:, 1] = (self.fase0 + self.vel * ts + math.pi) % (2 * math.pi) - math.pi

    def eventos(self, t, hp, ho):
        pan = (self.x[0] - CX) / 450
        # energía constante: la bola siempre rebota con fuerza y no se queda quieta abajo
        if self.nivel < self.k:
            sp = math.hypot(self.vx[0], self.vy[0])
            obj = math.sqrt(max(2 * self.gy * (self.y[0] - (CY - 430)), 260.0 ** 2))
            if sp > 1:
                self.vx[0] *= obj / sp
                self.vy[0] *= obj / sp
        if hp[0] > 0 and self.nivel < self.k:
            self.son.nota(t, pan, 0.4, minimo=0.0)
        if self.nivel < self.k:
            d = math.hypot(self.x[0] - CX, self.y[0] - CY)
            if d > self.radios[self.nivel] + 1:
                self.romper(self.nivel, t)
                self.nivel += 1
                self.col[0] = self.cols_anillo[min(self.nivel, self.k - 1)] if self.nivel < self.k else (255, 255, 255)
                if self.nivel == self.k:
                    self.fin = t + 1.8
        dt = 1 / FPS
        for f in self.frag:
            f["x"] += f["vx"] * dt
            f["y"] += f["vy"] * dt
            f["vy"] += 700 * dt
            f["a"] += f["w"] * dt
            f["vida"] -= dt / 1.3
        self.frag = [f for f in self.frag if f["vida"] > 0]

    def romper(self, k, t):
        self.anillos[k, 3] = 0
        R = self.radios[k]
        ga, gh = self.anillos[k, 1], self.anillos[k, 2]
        piezas = int(R / 9)
        for j in range(piezas):
            a = ga + gh + (2 * math.pi - 2 * gh) * (j + 0.5) / piezas
            v = self.rng.uniform(150, 480)
            self.frag.append(dict(x=CX + R * math.cos(a), y=CY + R * math.sin(a),
                                  vx=math.cos(a) * v + self.rng.uniform(-60, 60),
                                  vy=math.sin(a) * v + self.rng.uniform(-200, 20),
                                  a=a + math.pi / 2, w=self.rng.uniform(-8, 8),
                                  l=(2 * math.pi - 2 * gh) * R / piezas * 0.8, c=self.cols_anillo[k], vida=1.0))
        self.son.romper(t, (self.x[0] - CX) / 450)
        self.son.nota_bola(t + 0.02, 6 + k, 0, 0.35)

    def dibujar_fondo(self, capa, t):
        for k in range(self.nivel, self.k):
            R = int(self.radios[k])
            ga = math.degrees(self.anillos[k, 1])
            gh = math.degrees(self.anillos[k, 2])
            cv2.ellipse(capa, (int(CX), int(CY)), (R, R), 0, ga + gh, ga + 360 - gh, self.cols_anillo[k],
                        5, cv2.LINE_AA)
        for f in self.frag:
            dx, dy = math.cos(f["a"]) * f["l"] / 2, math.sin(f["a"]) * f["l"] / 2
            cv2.line(capa, p16(f["x"] - dx, f["y"] - dy), p16(f["x"] + dx, f["y"] + dy),
                     escalar(f["c"], f["vida"]), 5, cv2.LINE_AA, 4)


# ---------------------------------------------------------------------------- aplastador
PAL_GIRO = [
    dict(borde=(150, 110, 255), obst=(255, 80, 210), fondo=(10, 8, 22)),
    dict(borde=(60, 255, 140), obst=(60, 255, 140), fondo=(4, 14, 8)),
    dict(borde=(170, 225, 255), obst=(120, 200, 255), fondo=(8, 12, 26)),
    dict(borde=(255, 70, 200), obst=(255, 215, 70), fondo=(12, 8, 16)),
    dict(borde=(255, 120, 50), obst=(255, 200, 90), fondo=(14, 8, 6)),
]
PLATA = (200, 200, 212)


class Giratorio(Escena):
    """Aplastador: mecanismos que golpean contra la pared y se retiran (no barren el círculo).
    Cuando una pieza en movimiento aplasta una bola contra la pared u otra pieza, la bola revienta en
    dos de otro color que salen disparadas hacia el centro."""
    gy = 1100.0
    e_pared = 0.9
    v_min = 300.0          # rebote mínimo: ninguna bola se queda quieta pegada al borde
    colis = True
    e_bola = 0.9
    estela = 6
    t_max = 80.0
    VARIANTES = ["piston", "martillos", "biela", "doble"]

    def __init__(self, rng, son, variante=None):
        super().__init__(rng, son, variante)
        self.R = 440.0
        self.tab = np.full(M, self.R)
        self.tipo = self.variante
        self.pal = PAL_GIRO[rng.integers(len(PAL_GIRO))]
        self.fondo = self.pal["fondo"]
        self.periodo = rng.uniform(1.1, 1.5)
        self.giro = rng.uniform(0.25, 0.45) * rng.choice([-1, 1])
        self.fase0 = rng.uniform(0, 2 * math.pi)
        self.cap = int(rng.choice([200, 250, 300]))
        self.h0 = rng.random()
        self.r_bola = 11.0
        for _ in range(3):
            self.agregar(CX + rng.uniform(-200, 200), CY + rng.uniform(-150, 100), rng.uniform(-300, 300), -200,
                         self.r_bola, self.color_gen(0), 0, 0.0)
        g = self.geom(0.0)
        self.grosor = np.array([s[4] for s in g])
        self.movil = np.array([s[5] for s in g], bool)

    def color_gen(self, g):
        return arcoiris(g, 7, s=0.8, h0=self.h0)

    @staticmethod
    def golpe(u):
        """Avance del martillo en un ciclo: baja rápido, se queda un instante y sube despacio."""
        if u < 0.3:
            return 0.5 - 0.5 * math.cos(math.pi * u / 0.3)
        if u < 0.4:
            return 1.0
        return 1.0 - (u - 0.4) / 0.6

    def martillo(self, out, ang, frac, media):
        """Varilla desde el eje central + placa perpendicular que golpea contra la pared."""
        smin = 150.0
        smax = math.sqrt((self.R - 9.0) ** 2 - media ** 2) - 2.0      # la placa casi toca la pared
        smax = min(smax, self.R - 9.0 - 2 * self.r_bola + 4.0)          # hueco menor que una bola: aplasta
        sd = smin + (smax - smin) * frac
        ux, uy = math.cos(ang), math.sin(ang)
        px, py = CX + ux * sd, CY + uy * sd
        hx, hy = -uy * media, ux * media
        out.append((CX + ux * 20, CY + uy * 20, px, py, 5.0, True))
        out.append((px - hx, py - hy, px + hx, py + hy, 9.0, True))

    def geom(self, t):
        """Lista de segmentos (ax, ay, bx, by, medio_grosor, se_mueve)."""
        out = []
        u = (t / self.periodo) % 1.0
        if self.tipo == "piston":                 # una placa que golpea el fondo (la dirección oscila)
            ang = math.pi / 2 + 0.6 * math.sin(0.45 * t + self.fase0)
            self.martillo(out, ang, self.golpe(u), 115.0)
        elif self.tipo == "martillos":            # 3 martillos que giran despacio y golpean por turnos
            for j in range(3):
                ang = self.fase0 + self.giro * t + j * 2 * math.pi / 3
                self.martillo(out, ang, self.golpe((u + j / 3) % 1.0), 85.0)
        elif self.tipo == "doble":                # dos pistones abajo que se alternan
            for j, d in enumerate((-0.55, 0.55)):
                self.martillo(out, math.pi / 2 + d, self.golpe((u + 0.5 * j) % 1.0), 90.0)
        else:                                      # biela: manivela + biela + placa que sube y baja
            phi = 2 * math.pi * t / self.periodo + self.fase0
            rc, L, media = 100.0, 312.0, 115.0
            pin = (CX + rc * math.sin(phi), CY + rc * math.cos(phi))
            s = rc * math.cos(phi) + math.sqrt(L * L - (rc * math.sin(phi)) ** 2)
            pc = (CX, CY + s)
            out.append((CX, CY, pin[0], pin[1], 7.0, True))
            out.append((pin[0], pin[1], pc[0], pc[1], 6.0, True))
            out.append((pc[0] - media, pc[1], pc[0] + media, pc[1], 9.0, True))
        return out

    def actualizar(self, ts, dt):
        g0, g1 = self.geom(ts), self.geom(ts + dt)
        self.seg_prev = np.array([s[:4] for s in g0])
        self.seg = np.array([s[:4] for s in g1])

    def eventos(self, t, hp, ho):
        n = self.n
        sp = np.hypot(self.vx[:n], self.vy[:n])
        k = np.minimum(1.0, 1300.0 / (sp + 1e-9))           # que ninguna pieza las lance a lo loco
        self.vx[:n] *= k
        self.vy[:n] *= k
        x, y, rb = self.x[:n], self.y[:n], self.rb[:n]
        for i in np.flatnonzero(hp[:n] + ho[:n] > 0)[:2]:
            self.son.nota_bola(t, int(self.gen[i]) + int(i), (self.x[i] - CX) / self.R, 0.22)

        # --- bolas aplastadas: tocan una pieza en movimiento que las empuja y además otra pieza o la pared
        seg, prev = self.seg, self.seg_prev
        ax, ay, bx, by = seg[:, 0:1], seg[:, 1:2], seg[:, 2:3], seg[:, 3:4]
        abx, aby = bx - ax, by - ay
        u = np.clip(((x[None] - ax) * abx + (y[None] - ay) * aby) / (abx * abx + aby * aby + 1e-9), 0, 1)
        qx, qy = ax + u * abx, ay + u * aby
        d = np.hypot(x[None] - qx, y[None] - qy)
        toca = d < rb[None] + self.grosor[:, None] + 2.5
        pqx = prev[:, 0:1] + u * (prev[:, 2:3] - prev[:, 0:1])
        pqy = prev[:, 1:2] + u * (prev[:, 3:4] - prev[:, 1:2])
        vnx, vny = (qx - pqx) * FPS * SUB, (qy - pqy) * FPS * SUB
        empuja = ((x[None] - qx) * vnx + (y[None] - qy) * vny) / (d + 1e-9) > 25
        toca_movil = np.any(toca & self.movil[:, None] & empuja, axis=0)
        pared = np.hypot(x - CX, y - CY) > self.R - rb - 2.5
        contactos = toca.sum(axis=0) + pared
        aplastadas = np.flatnonzero(toca_movil & (contactos >= 2) & (t - self.nacio[:n] > 0.35))

        for i in aplastadas[:12]:
            g = int(self.gen[i]) + 1
            col = self.color_gen(g)
            self.chispazo(self.x[i], self.y[i], self.col[i], 12, t)
            self.son.pop_lim(t, (self.x[i] - CX) / self.R, 0.4)
            self.son.nota_bola(t, g + 3, (self.x[i] - CX) / self.R, 0.3)
            # sale disparada hacia el centro (lejos de la pared y de la pieza)
            dx, dy = CX - self.x[i], CY - self.y[i]
            dd = math.hypot(dx, dy) + 1e-9
            sp_ = self.rng.uniform(750, 950)
            self.vx[i], self.vy[i] = dx / dd * sp_, dy / dd * sp_
            self.x[i] += dx / dd * 6
            self.y[i] += dy / dd * 6
            if self.n < self.cap:
                self.dividir_lado(i, t, self.rng.uniform(0.3, 0.55) * self.rng.choice([-1, 1]), col)
            else:
                self.col[i] = col
                self.gen[i] = g
                self.nacio[i] = t

        if self.n >= self.cap and self.fin is None:
            self.fin = t + 6.0

    def dibujar_fondo(self, capa, t):
        cv2.circle(capa, (int(CX), int(CY)), int(self.R), self.pal["borde"], 5, cv2.LINE_AA)

    def dibujar_encima(self, capa, t):
        g = self.geom(t)
        for (ax, ay, bx, by, gr, mov) in g:
            cv2.line(capa, p16(ax, ay), p16(bx, by), PLATA, int(gr * 2), cv2.LINE_AA, 4)
            cv2.line(capa, p16(ax, ay), p16(bx, by), (120, 120, 132), max(2, int(gr * 0.6)), cv2.LINE_AA, 4)
        juntas = [(CX, CY)]
        if self.tipo == "biela":
            juntas += [(g[0][2], g[0][3]), (g[1][2], g[1][3])]
        for px, py in juntas:
            cv2.circle(capa, p16(px, py), 15 * S4, PLATA, -1, cv2.LINE_AA, 4)
            cv2.circle(capa, p16(px, py), 6 * S4, (60, 60, 70), -1, cv2.LINE_AA, 4)
        self.dibujar_efectos(capa, t)


# ---------------------------------------------------------------------------- formas polares
def tab_poligono(k, circunradio, rot=-math.pi / 2):
    """r(θ) de un polígono regular de k lados (un vértice apuntando a 'rot')."""
    ap = circunradio * math.cos(math.pi / k)
    u = (TH - rot - math.pi / k) % (2 * math.pi / k) - math.pi / k
    return ap / np.cos(u)


def tab_forma(nombre, R):
    if nombre == "circulo":
        return np.full(M, R)
    lados = {"triangulo": 3, "cuadrado": 4, "hexagono": 6, "octogono": 8}[nombre]
    rot = -math.pi / 4 if lados == 4 else -math.pi / 2
    return tab_poligono(lados, R, rot)


def poli_tab(tab, paso=2):
    return np.array([p16(CX + math.cos(TH[j]) * tab[j], CY + math.sin(TH[j]) * tab[j])
                     for j in range(0, M, paso)], np.int32)


# ---------------------------------------------------------------------------- elipse (focos)
class Foco(Escena):
    """Elipse con sus dos focos marcados. Empieza 1 bola en un foco; cada vez que una bola pasa por
    un foco se divide en dos. Por la propiedad de la elipse, todas vuelven a pasar por los focos a la vez."""
    fisico = False
    estela = 60
    grosor_estela = 2
    fondo = (8, 8, 16)
    t_max = 80.0
    VARIANTES = ["alta", "media", "estrecha"]

    def __init__(self, rng, son, variante=None):
        super().__init__(rng, son, variante)
        self.a, self.b = {"alta": (330.0, 560.0), "media": (370.0, 520.0), "estrecha": (270.0, 590.0)}[self.variante]
        self.tab = self.a * self.b / np.sqrt((self.b * np.cos(TH)) ** 2 + (self.a * np.sin(TH)) ** 2)
        c = math.sqrt(self.b ** 2 - self.a ** 2)
        self.puntos = [(CX, CY - c), (CX, CY + c)]
        self.pulso = [-9.0, -9.0]
        self.borde = [(255, 70, 220), (90, 200, 255), (255, 200, 70), (120, 255, 160)][rng.integers(4)]
        self.cap = 1024
        self.h0 = rng.random()
        self.hist = np.zeros((self.estela, MAXN, 2))
        v = rng.uniform(420, 500)
        a = math.pi / 2 + rng.choice([-1, 1]) * rng.uniform(0.5, 2.3)
        self.agregar(*self.puntos[0], math.cos(a) * v, math.sin(a) * v, 8.0, self.color_gen(0), 0, 0.0)

    def color_gen(self, g):
        return arcoiris(g, 8, s=0.75, h0=self.h0)

    def eventos(self, t, hp, ho):
        for i, k in self.cruces(self.puntos, 14, t, 0.4):
            self.pulso[k] = t
            if self.n < self.cap:
                g = int(self.gen[i]) + 1
                self.dividir(i, t, self.rng.uniform(0.07, 0.25) * self.rng.choice([-1, 1]), self.color_gen(g))
                self.son.nota_bola(t, g, (self.x[i] - CX) / 330, 0.25)
        for i in np.flatnonzero(hp[:self.n] > 0)[:2]:
            self.son.nota_bola(t, int(i), (self.x[i] - CX) / 330, 0.12)
        if self.n >= self.cap and self.fin is None:
            self.fin = t + 6.0

    def dibujar_fondo(self, capa, t):
        cv2.ellipse(capa, (int(CX), int(CY)), (int(self.a), int(self.b)), 0, 0, 360, self.borde, 5, cv2.LINE_AA)

    def dibujar_encima(self, capa, t):
        for k, F in enumerate(self.puntos):
            u = min(1.0, (t - self.pulso[k]) / 0.4)
            cv2.circle(capa, p16(*F), int((12 + 10 * (1 - u)) * S4), escalar((255, 210, 90), 1.6 - 0.6 * u),
                       2 + int(3 * (1 - u)), cv2.LINE_AA, 4)


# ---------------------------------------------------------------------------- flor (simétrica)
class Flor(Escena):
    """Flor de k pétalos con un punto en cada pétalo y otro en el centro. Empieza 1 bola en el centro;
    cada vez que una bola pasa por un punto se divide en dos.

    Simetría exacta: solo se simulan las bolas 'base' y se dibujan todas sus copias giradas y reflejadas
    (como un caleidoscopio), así lo que pasa en un pétalo pasa a la vez en todos."""
    estela = 6
    fondo = (4, 4, 8)
    t_max = 80.0
    VARIANTES = [3, 4, 5, 6, 7, 8]

    def __init__(self, rng, son, variante=None):
        super().__init__(rng, son, variante)
        k = self.k = int(self.variante)
        R = 500.0
        prof = rng.uniform(0.28, 0.40)
        expo = rng.uniform(0.6, 1.0)
        self.tab = R * ((1 - prof) + prof * np.abs(np.cos(k * (TH + math.pi / 2) / 2)) ** expo)
        self.borde = [(255, 235, 190), (190, 230, 255), (255, 190, 240), (200, 255, 210)][rng.integers(4)]
        self.cap = int(rng.choice([800, 1000, 1200]))          # bolas visibles al final
        self.h0 = rng.random()
        rm = R * (1 - prof * 0.45) * rng.uniform(0.7, 0.8)
        self.puntos = [(CX + math.cos(-math.pi / 2 + j * 2 * math.pi / k) * rm,
                        CY + math.sin(-math.pi / 2 + j * 2 * math.pi / k) * rm) for j in range(k)] + [(CX, CY)]
        self.pulso = [-9.0, -9.0]                               # pétalos, centro
        self.hist = np.zeros((self.estela, MAXN, 2))
        self.eje = np.zeros(MAXN, bool)
        self.v0 = rng.uniform(460, 560)
        self.t0 = 0.7
        self.lanzada = False
        self.agregar(CX, CY, 0.0, 0.0, 8.0, self.color_gen(0), 0, 0.0)
        self.eje[0] = True
        self.poli = poli_tab(self.tab, 4)
        ang = [2 * math.pi * j / k for j in range(k)]
        self.rot = [(math.cos(a), math.sin(a)) for a in ang]

    def color_gen(self, g):
        return arcoiris(g, 7, s=0.75, h0=self.h0)

    def visibles(self):
        n = self.n
        return int(np.sum(np.where(self.eje[:n], self.k, 2 * self.k)))

    def eventos(self, t, hp, ho):
        if not self.lanzada:
            if t < self.t0:
                return
            self.lanzada = True
            self.vy[0] = -self.v0
            self.nacio[0] = t
            self.pulso[1] = t
            self.son.nota_bola(t, 0, 0, 0.4)
        for i, k in self.cruces(self.puntos, 22, t, 0.5):
            self.pulso[0 if k < self.k else 1] = t
            if self.visibles() >= self.cap:
                continue
            g = int(self.gen[i]) + 1
            d = self.rng.uniform(0.12, 0.4)
            if self.eje[i]:                  # bola sobre un eje de simetría: su reflejo es ella misma
                vx, vy = self.vx[i], self.vy[i]
                self.vx[i], self.vy[i] = vx * math.cos(d) - vy * math.sin(d), vx * math.sin(d) + vy * math.cos(d)
                self.eje[i] = False
                self.col[i] = self.color_gen(g)
                self.gen[i] = g
                self.nacio[i] = t
            else:
                self.dividir(i, t, d * self.rng.choice([-1, 1]), self.color_gen(g))
            self.son.nota_bola(t, g, 0, 0.25)
        for i in np.flatnonzero(hp[:self.n] > 0)[:1]:
            self.son.nota_bola(t, int(i), 0, 0.12)
        if self.visibles() >= self.cap and self.fin is None:
            self.fin = t + 6.0

    def copias(self, px, py, eje):
        """Todas las imágenes simétricas de los puntos (px, py) relativos al centro."""
        out = []
        for c, s in self.rot:
            out.append((px * c - py * s, px * s + py * c, None))
            out.append((-px * c - py * s, -px * s + py * c, eje))   # reflejo (x -> -x) y giro
        return out

    def dibujar_fondo(self, capa, t):
        cv2.polylines(capa, [self.poli], True, self.borde, 4, cv2.LINE_AA, 4)

    def dibujar_bolas(self, capa, t):
        n = self.n
        L = min(self.hist.shape[0], max(3, int(4000 / max(self.visibles(), 1))))
        hx = self.hist[:L, :n, 0] - CX
        hy = self.hist[:L, :n, 1] - CY
        eje = self.eje[:n]
        cols = self.col[:n]
        imgs = self.copias(hx, hy, eje)
        f_hilo = 0.45 * min(1.0, 120.0 / max(self.visibles(), 1)) + 0.05
        for X, Y, mascara in imgs:
            for i in range(n):
                if mascara is not None and mascara[i]:
                    continue
                c = cols[i]
                cv2.line(capa, p16(CX, CY), p16(CX + X[0, i], CY + Y[0, i]), escalar(c, f_hilo), 1, cv2.LINE_AA, 4)
                for k in range(L - 1):
                    cv2.line(capa, p16(CX + X[k, i], CY + Y[k, i]), p16(CX + X[k + 1, i], CY + Y[k + 1, i]),
                             escalar(c, (1 - k / L) * 0.75), self.grosor_estela, cv2.LINE_AA, 4)
        for X, Y, mascara in imgs:
            for i in range(n):
                if mascara is not None and mascara[i]:
                    continue
                bola(capa, CX + X[0, i], CY + Y[0, i], self.rb[i], cols[i])

    def dibujar_encima(self, capa, t):
        for k, P in enumerate(self.puntos):
            u = min(1.0, (t - self.pulso[0 if k < self.k else 1]) / 0.4)
            cv2.circle(capa, p16(*P), int((12 + 12 * (1 - u)) * S4), escalar((230, 190, 100), 1.6 - 0.6 * u),
                       2 + int(3 * (1 - u)), cv2.LINE_AA, 4)
            cv2.circle(capa, p16(*P), 3 * S4, (230, 190, 100), -1, cv2.LINE_AA, 4)


# ---------------------------------------------------------------------------- jaula
PAL_JAULA = [((255, 95, 35), (240, 240, 240), (14, 11, 10)), ((60, 200, 255), (255, 240, 200), (8, 11, 16)),
             ((255, 60, 120), (255, 230, 240), (14, 8, 12)), ((120, 255, 90), (240, 255, 240), (8, 13, 8)),
             ((255, 200, 50), (255, 255, 255), (13, 12, 8)), ((180, 110, 255), (240, 235, 255), (11, 9, 16))]


class Jaula(Escena):
    """Cada bote contra la pared levanta un pincho de la jaula (crece suave) y parte la bola en dos más
    pequeñas. La jaula se va cerrando mientras se llena de bolas."""
    estela = 7
    colis = True
    t_max = 80.0
    VARIANTES = ["circulo", "hexagono", "octogono", "cuadrado"]

    def __init__(self, rng, son, variante=None):
        super().__init__(rng, son, variante)
        self.R = 440.0 if self.variante != "cuadrado" else 470.0
        self.base = tab_forma(self.variante, self.R)
        self.objetivo = self.base.copy()
        self.tab = self.base.copy()
        self.cjaula, cbola, self.fondo = PAL_JAULA[rng.integers(len(PAL_JAULA))]
        self.estilo = str(rng.choice(["pico", "curva", "escalon"]))
        self.v0 = rng.uniform(380, 480)
        self.cap = int(rng.choice([250, 350, 450]))
        self.r_min = 5.0
        r0 = rng.uniform(26, 44)
        a = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(0, 0.35) * self.R
        b = rng.uniform(0, 2 * math.pi)
        self.agregar(CX + math.cos(a) * d, CY + math.sin(a) * d, math.cos(b) * self.v0, math.sin(b) * self.v0,
                     r0, cbola, 0, 0.0)
        self.h0 = rng.random()
        self.r_obj = np.zeros(MAXN)
        self.r_obj[0] = r0
        self.poli_base = poli_tab(self.base, 2)
        self.capa_jaula = None
        self.pinchos_frame = 0

    def color_gen(self, g):
        return arcoiris(g, 8, s=0.55, h0=self.h0)

    def perfil(self, u):
        if self.estilo == "pico":
            return 1 - u
        if self.estilo == "curva":
            return np.cos(u * math.pi / 2) ** 2
        return np.where(u < 0.55, 1.0, (1 - u) / 0.45)

    def pincho(self, th):
        r_hit = float(np.interp(th, TH, self.objetivo, period=2 * math.pi))
        base_hit = float(np.interp(th, TH, self.base, period=2 * math.pi))
        prof = self.rng.uniform(25, 60)
        fondo_v = max(r_hit - prof, base_hit * 0.58)
        w = self.rng.uniform(0.06, 0.14)
        dth = np.abs((TH - th + np.pi) % (2 * np.pi) - np.pi)
        m = dth < w
        nuevo = fondo_v + (self.objetivo[m] - fondo_v) * (1 - self.perfil(dth[m] / w))
        self.objetivo[m] = np.minimum(self.objetivo[m], nuevo)

    def eventos(self, t, hp, ho):
        n = self.n
        # la jaula y las bolas cambian poco a poco (nada de saltos bruscos)
        dif = self.objetivo - self.tab
        if np.abs(dif).max() > 0.2:
            self.tab += dif * 0.16
            self.capa_jaula = None
        self.rb[:n] += (self.r_obj[:n] - self.rb[:n]) * 0.2
        sp = np.hypot(self.vx[:n], self.vy[:n]) + 1e-9          # velocidad constante
        self.vx[:n] *= self.v0 / sp
        self.vy[:n] *= self.v0 / sp
        pinchos = 0
        notas = 0
        for i in np.flatnonzero(hp[:n] > 0):
            if t - self.nacio[i] < 0.3:              # solo para que las dos bolas nuevas se separen
                continue
            th = math.atan2(self.y[i] - CY, self.x[i] - CX)
            # si es el pincho el que está creciendo contra la bola, no cuenta como rebote
            if abs(float(np.interp(th, TH, self.objetivo, period=2 * math.pi))
                   - float(np.interp(th, TH, self.tab, period=2 * math.pi))) > 1.5:
                continue
            if pinchos < 3:
                self.pincho(th)
                pinchos += 1
            if notas < 3:
                self.son.nota_bola(t, int(self.gen[i]) + 1, (self.x[i] - CX) / self.R, 0.3)
                notas += 1
            if self.n < self.cap:
                g = int(self.gen[i]) + 1
                nuevo_r = max(self.r_min, self.r_obj[i] * 0.85)
                self.r_obj[i] = nuevo_r
                self.dividir_lado(i, t, self.rng.uniform(0.35, 0.6) * self.rng.choice([-1, 1]), self.color_gen(g))
                self.r_obj[self.n - 1] = nuevo_r
            else:
                self.nacio[i] = t
        if self.n >= self.cap and self.fin is None:
            self.fin = t + 6.0

    def dibujar_fondo(self, capa, t):
        if self.capa_jaula is None:
            cj = np.zeros_like(capa)
            cv2.fillPoly(cj, [self.poli_base], escalar(self.cjaula, 0.13), cv2.LINE_AA, 4)
            for j in range(0, M, 32):                         # rayado radial
                a, r, rb = TH[j], self.tab[j], self.base[j]
                if r < rb - 1:
                    cv2.line(cj, p16(CX + math.cos(a) * rb, CY + math.sin(a) * rb),
                             p16(CX + math.cos(a) * r, CY + math.sin(a) * r), escalar(self.cjaula, 0.32), 1,
                             cv2.LINE_AA, 4)
            pts = poli_tab(self.tab, 2)
            cv2.fillPoly(cj, [pts], (0, 0, 0), cv2.LINE_AA, 4)
            cv2.polylines(cj, [pts], True, self.cjaula, 3, cv2.LINE_AA, 4)
            cv2.polylines(cj, [self.poli_base], True, self.cjaula, 4, cv2.LINE_AA, 4)
            self.capa_jaula = cj
        np.copyto(capa, self.capa_jaula)


# ---------------------------------------------------------------------------- arcos
PAL_ARCOS = [[(255, 70, 200), (60, 220, 255), (255, 220, 60), (120, 255, 120)],
             [(255, 120, 40), (255, 60, 120), (255, 210, 80), (200, 90, 255)],
             [(60, 255, 200), (90, 140, 255), (200, 255, 90), (255, 255, 255)]]


class Arcos(Escena):
    """La pared tiene tramos brillantes que giran. Si una bola choca contra un tramo brillante,
    se divide en dos y toma su color; el resto de la pared solo la hace rebotar."""
    e_pared = 1.0
    colis = True
    e_bola = 1.0
    estela = 6
    t_max = 80.0
    VARIANTES = [1, 2, 3, 4]

    def __init__(self, rng, son, variante=None):
        super().__init__(rng, son, variante)
        self.R = 440.0
        self.tab = np.full(M, self.R)
        self.m = int(self.variante)
        pal = PAL_ARCOS[rng.integers(len(PAL_ARCOS))]
        self.cols_arco = [pal[j % len(pal)] for j in range(self.m)]
        self.hw = rng.uniform(0.2, 0.34) if self.m > 1 else rng.uniform(0.6, 0.8)
        self.w = rng.uniform(0.5, 1.1) * rng.choice([-1, 1])
        self.fase = rng.uniform(0, 2 * math.pi)
        self.pulso = [-9.0] * self.m
        self.fondo = (8, 8, 14)
        self.cap = int(rng.choice([400, 550, 700]))
        self.v0 = rng.uniform(420, 520)
        b = rng.uniform(0, 2 * math.pi)
        self.agregar(CX, CY, math.cos(b) * self.v0, math.sin(b) * self.v0, 9.0, (240, 240, 240), 0, 0.0)

    def angulos(self, t):
        return [self.fase + self.w * t + j * 2 * math.pi / self.m for j in range(self.m)]

    def eventos(self, t, hp, ho):
        n = self.n
        sp = np.hypot(self.vx[:n], self.vy[:n]) + 1e-9            # velocidad constante, sin gravedad
        self.vx[:n] *= self.v0 / sp
        self.vy[:n] *= self.v0 / sp
        angs = self.angulos(t)
        notas = 0
        for i in np.flatnonzero(hp[:n] > 0):
            if t - self.nacio[i] < 0.3:
                continue
            th = math.atan2(self.y[i] - CY, self.x[i] - CX)
            for j, a in enumerate(angs):
                if abs((th - a + math.pi) % (2 * math.pi) - math.pi) < self.hw:
                    self.pulso[j] = t
                    if self.n < self.cap:
                        self.dividir(i, t, self.rng.uniform(0.3, 0.6) * self.rng.choice([-1, 1]), self.cols_arco[j])
                    if notas < 3:
                        self.son.nota_bola(t, j * 2 + notas, (self.x[i] - CX) / self.R, 0.25)
                        notas += 1
                    break
        if self.n >= self.cap and self.fin is None:
            self.fin = t + 6.0

    def dibujar_fondo(self, capa, t):
        cv2.circle(capa, (int(CX), int(CY)), int(self.R), (70, 70, 90), 3, cv2.LINE_AA)
        for j, a in enumerate(self.angulos(t)):
            u = min(1.0, (t - self.pulso[j]) / 0.25)
            c = escalar(self.cols_arco[j], 1.5 - 0.5 * u)
            a0, a1 = math.degrees(a - self.hw), math.degrees(a + self.hw)
            cv2.ellipse(capa, (int(CX), int(CY)), (int(self.R), int(self.R)), 0, a0, a1, c, 10 + int(6 * (1 - u)),
                        cv2.LINE_AA)


# ---------------------------------------------------------------------------- choques
class Choques(Escena):
    """Sin gravedad. Cada vez que dos bolas chocan entre ellas, se duplican y cambian de color."""
    e_pared = 1.0
    colis = True
    e_bola = 1.0
    estela = 8
    t_max = 80.0
    VARIANTES = ["circulo", "hexagono", "octogono", "cuadrado"]

    def __init__(self, rng, son, variante=None):
        super().__init__(rng, son, variante)
        R = 450.0 if self.variante != "cuadrado" else 480.0
        self.tab = tab_forma(self.variante, R)
        self.poli = poli_tab(self.tab, 2)
        area = 0.5 * float(np.sum(self.tab ** 2)) * (2 * math.pi / M)
        self.r_b = 9.0
        self.cap = int(min(rng.choice([500, 700, 900]), 0.33 * area / (math.pi * self.r_b ** 2)))
        self.borde = [(120, 200, 255), (255, 120, 220), (255, 210, 90), (120, 255, 170)][rng.integers(4)]
        self.fondo = (8, 8, 16)
        self.h0 = rng.random()
        self.v0 = rng.uniform(260, 330)
        a = rng.uniform(-0.6, 0.6)                    # salen una contra la otra: el primer choque es seguro
        for sgn in (-1, 1):
            self.agregar(CX + sgn * 220 * math.cos(a), CY + sgn * 220 * math.sin(a),
                         -sgn * math.cos(a) * self.v0, -sgn * math.sin(a) * self.v0,
                         self.radio(2), self.color_gen(0 if sgn < 0 else 4), 0, -9.0)

    def radio(self, n):
        """Bolas grandes al principio (chocan enseguida) que encogen a medida que hay más."""
        return float(np.clip(170.0 / math.sqrt(max(n, 1)), self.r_b, 40.0))

    def color_gen(self, g):
        return arcoiris(g, 8, s=0.75, h0=self.h0)

    def eventos(self, t, hp, ho, hb=None, pares=None, npar=None):
        n = self.n
        sp = np.hypot(self.vx[:n], self.vy[:n]) + 1e-9
        self.vx[:n] *= self.v0 / sp
        self.vy[:n] *= self.v0 / sp
        self.rb[:n] += (self.radio(n) - self.rb[:n]) * 0.1
        if pares is None:
            return
        listas = (t - self.nacio[:n]) > 0.3              # solo para que las bolas recién nacidas se separen
        usadas = set()
        choques = 0
        for k in range(int(npar[0])):
            i, j = int(pares[k, 0]), int(pares[k, 1])
            if i in usadas or j in usadas or not (listas[i] and listas[j]):
                continue
            if self.n + 2 > self.cap or choques >= 6:
                break
            usadas.update((i, j))
            g = max(int(self.gen[i]), int(self.gen[j])) + 1
            col = self.color_gen(g)
            self.chispazo((self.x[i] + self.x[j]) / 2, (self.y[i] + self.y[j]) / 2, col, 6, t)
            for b in (i, j):                              # las dos bolas del choque se duplican a la vez
                self.dividir_lado(b, t, self.rng.uniform(0.35, 0.6) * self.rng.choice([-1, 1]), col)
            if choques < 3:
                self.son.nota_bola(t, g + choques, (self.x[i] - CX) / 450, 0.22)
            choques += 1
        if self.n >= self.cap - 2 and self.fin is None:
            self.fin = t + 6.0

    def dibujar_fondo(self, capa, t):
        cv2.polylines(capa, [self.poli], True, self.borde, 5, cv2.LINE_AA, 4)

    def dibujar_encima(self, capa, t):
        self.dibujar_efectos(capa, t)


ESCENAS = {"anillos": Anillos, "elipse": Foco, "flor": Flor, "aplastador": Giratorio, "jaula": Jaula,
           "arcos": Arcos, "choques": Choques,
           "foco": Foco, "giratorio": Giratorio}          # nombres antiguos


def variantes(escena):
    return [str(v) for v in ESCENAS[escena].VARIANTES]


# ============================================================================ render
def renderizar(escena, semilla, salida, variante=None):
    rng = np.random.default_rng(semilla)
    son = Son(rng)
    cls = ESCENAS[escena]
    if variante is not None:
        tipo = type(cls.VARIANTES[0])
        variante = tipo(variante)
    esc = cls(rng, son, variante)
    if esc.hist is None:
        esc.hist = np.zeros((esc.estela, MAXN, 2))
        esc.hist[:, :esc.n, 0] = esc.x[:esc.n]
        esc.hist[:, :esc.n, 1] = esc.y[:esc.n]
    bg = fondo(esc.fondo)
    hp = np.zeros(MAXN, np.int32)
    ho = np.zeros(MAXN, np.int32)
    hb = np.zeros(MAXN, np.int32)
    pares = np.zeros((4096, 2), np.int32)
    npar = np.zeros(1, np.int32)
    dt = 1.0 / (FPS * SUB)

    tmp = tempfile.mkdtemp(prefix="neon_")
    vid, aud = os.path.join(tmp, "v.mp4"), os.path.join(tmp, "a.wav")
    ff = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "21",
         "-b:v", "0", "-maxrate", "20M", "-bufsize", "40M", "-g", "120", "-pix_fmt", "yuv420p", vid],
        stdin=subprocess.PIPE)
    f = 0
    while True:
        t = f / FPS
        hp[:] = 0
        ho[:] = 0
        hb[:] = 0
        npar[0] = 0
        for s in range(SUB):
            ts = t + s * dt
            esc.actualizar(ts, dt)
            paso(esc.x, esc.y, esc.vx, esc.vy, esc.rb, esc.n, dt, esc.gx, esc.gy, esc.tab, esc.usar_tab,
                 esc.e_pared, esc.v_min, esc.fisico, esc.seg, esc.seg_prev, esc.grosor, esc.anillos,
                 esc.colis, esc.e_bola, hp, ho, hb, pares, npar)
        if isinstance(esc, Choques):
            esc.eventos(t, hp, ho, hb, pares, npar)
        else:
            esc.eventos(t, hp, ho)
        esc.hist = np.roll(esc.hist, 1, axis=0)
        esc.hist[0, :esc.n, 0] = esc.x[:esc.n]
        esc.hist[0, :esc.n, 1] = esc.y[:esc.n]

        capa = np.zeros((H, W, 3), np.uint8)
        esc.dibujar_fondo(capa, t)
        esc.dibujar_bolas(capa, t)
        esc.dibujar_encima(capa, t)
        ff.stdin.write(componer(capa, bg).tobytes())
        f += 1
        if (esc.fin is not None and t >= esc.fin) or t >= esc.t_max:
            break
    ff.stdin.close()
    ff.wait()
    dur = f / FPS
    son.guardar_hasta(aud, dur)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", vid, "-i", aud, "-c:v", "copy", "-c:a", "aac",
                    "-b:a", "192k", "-shortest", "-movflags", "+faststart", salida], check=True)
    os.remove(vid)
    os.remove(aud)
    os.rmdir(tmp)
    n_vis = esc.visibles() if isinstance(esc, Flor) else esc.n
    return {"duracion": round(dur, 1), "bolas": int(n_vis), "variante": str(esc.variante)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--escena", default="anillos", choices=list(ESCENAS))
    ap.add_argument("--variante", default=None, help="ver variantes(escena); por defecto, al azar")
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--salida", default="prueba.mp4")
    a = ap.parse_args()
    print(renderizar(a.escena, a.semilla, a.salida, a.variante))
