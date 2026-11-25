"""Motor de simulación + render para vídeos 'satisfying' de bolas (1080x1920, 60 fps).

Física (igual en todos los modos):
  - Gravedad fija hacia abajo.
  - Choques elásticos con la pared. Entre bolas se pierde un poco de energía y se
    repone despacio, así la masa de bolas sigue "viva" sin explotar sola.
  - Cada bola nueva nace de un choque real (con la pared, una bomba o el anillo).

Modos:
  multiplica   : 1 bola; cada choque con la pared crea otra. Al final el círculo revienta.
  batalla      : 4 colores; cada choque crea una bola de su color. Al final se anuncia el ganador.
  escape       : anillo interior que gira con un hueco; cada bola que escapa crea 2 en el centro.
  rompe        : la pared tiene vida; cada choque le quita 1. Cuando se rompe -> explosión y x2.
  suma_vs_mult : dos círculos. Arriba cada rotura de la pared da +1000 bolas; abajo, x2.
                 Se ve cómo lo que suma va ganando... hasta que lo exponencial lo adelanta.
  bombas       : bombas con vida dentro del círculo. Las bolas las golpean; al explotar
                 dan +N bolas o x2 a todas. Los valores van subiendo.

Uso directo (prueba rápida):
  python motor.py --modo rompe --duracion 20 --salida prueba.mp4
"""
import argparse
import colorsys
import math
import os
import subprocess
import tempfile
import wave

import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import lfilter

W, H, FPS = 1080, 1920, 60
SUB = 4               # subpasos de física por fotograma
GRAV = 900.0          # gravedad (px/s²) para un círculo de radio 460; se escala con el radio
UMBRAL = 90.0         # velocidad normal mínima para que un choque cuente
SR = 44100            # frecuencia de muestreo del audio
CX, CY, R0 = 540.0, 1000.0, 460.0   # círculo de los modos de una sola arena

FUENTES = ["C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]

PALETAS = {
    "arcoiris": None,  # se calcula por tono
    "fuego":   [(255, 245, 140), (255, 180, 40), (255, 90, 30), (215, 25, 70), (140, 30, 150)],
    "oceano":  [(150, 255, 235), (40, 205, 255), (60, 115, 255), (145, 75, 255), (255, 95, 215)],
    "neon":    [(60, 255, 30), (0, 255, 200), (0, 165, 255), (190, 0, 255), (255, 0, 150)],
    "oro":     [(255, 255, 255), (255, 235, 160), (255, 205, 70), (235, 150, 25), (190, 95, 20)],
    "hielo":   [(255, 255, 255), (200, 240, 255), (130, 200, 255), (90, 140, 255), (170, 120, 255)],
}
EQUIPOS = [((255, 75, 75), "RED", "ROJO"), ((60, 145, 255), "BLUE", "AZUL"),
           ((70, 225, 115), "GREEN", "VERDE"), ((255, 210, 50), "YELLOW", "AMARILLO")]

TEXTOS = {
    "en": {"multiplica": "1 ball \u2192 {cap} balls", "batalla": "Which color wins?",
           "escape": "Every escape = 2 new balls", "rompe": "Every time the wall breaks: \u00d72",
           "suma_vs_mult": "+{suma} vs \u00d72 \u2014 which wins?", "bombas": "Every bomb multiplies the balls",
           "gana": "{nombre} WINS!", "pared": "WALL {hp}", "sep": ","},
    "es": {"multiplica": "1 bola \u2192 {cap} bolas", "batalla": "\u00bfQu\u00e9 color gana?",
           "escape": "Cada escape = 2 bolas nuevas", "rompe": "Cada vez que rompe la pared: \u00d72",
           "suma_vs_mult": "+{suma} vs \u00d72 \u00bfcu\u00e1l gana?", "bombas": "Cada bomba multiplica las bolas",
           "gana": "\u00a1GANA EL {nombre}!", "pared": "PARED {hp}", "sep": "."},
}


# ============================================================================ física
@njit(cache=True)
def fisica(x, y, vx, vy, golpe, zona, n, r, dt, gx, gy, cx, cy, R, pared, e_bola, iters,
           cabeza, sig, anillo, rin, gap_ang, gap_half, bx, by, br, bg, nb, vmax):
    for i in range(n):
        vx[i] += gx * dt
        vy[i] += gy * dt
        x[i] += vx[i] * dt
        y[i] += vy[i] * dt

    # --- bola-bola con rejilla espacial (solo bolas de la misma zona)
    cs = 2.0 * r
    ox = cx - R - cs
    oy = cy - R - cs
    gw = int((2.0 * R + 2.0 * cs) / cs) + 1
    while gw * gw > cabeza.shape[0]:
        gw -= 1
    md = 2.0 * r
    md2 = md * md
    tope = 0.35 * r          # corrección máxima por iteración: evita "estallidos" al nacer bolas encima
    for _ in range(iters):
        for c in range(gw * gw):
            cabeza[c] = -1
        for i in range(n):
            ix = int((x[i] - ox) / cs)
            iy = int((y[i] - oy) / cs)
            if ix >= 0 and ix < gw and iy >= 0 and iy < gw:
                c = iy * gw + ix
                sig[i] = cabeza[c]
                cabeza[c] = i
        for i in range(n):
            ix = int((x[i] - ox) / cs)
            iy = int((y[i] - oy) / cs)
            if ix < 0 or ix >= gw or iy < 0 or iy >= gw:
                continue
            for ddy in range(-1, 2):
                jy = iy + ddy
                if jy < 0 or jy >= gw:
                    continue
                for ddx in range(-1, 2):
                    jx = ix + ddx
                    if jx < 0 or jx >= gw:
                        continue
                    j = cabeza[jy * gw + jx]
                    while j != -1:
                        if j > i and zona[j] == zona[i]:
                            dx = x[j] - x[i]
                            dy = y[j] - y[i]
                            d2 = dx * dx + dy * dy
                            if d2 < md2 and d2 > 1e-12:
                                d = math.sqrt(d2)
                                nx = dx / d
                                ny = dy / d
                                ov = min((md - d) * 0.5, tope)
                                x[i] -= nx * ov
                                y[i] -= ny * ov
                                x[j] += nx * ov
                                y[j] += ny * ov
                                rv = (vx[j] - vx[i]) * nx + (vy[j] - vy[i]) * ny
                                if rv < 0.0:
                                    imp = -(1.0 + e_bola) * rv * 0.5
                                    vx[i] -= imp * nx
                                    vy[i] -= imp * ny
                                    vx[j] += imp * nx
                                    vy[j] += imp * ny
                        j = sig[j]

    for i in range(n):
        # --- bombas (obstáculos circulares fijos)
        for k in range(nb):
            dx = x[i] - bx[k]
            dy = y[i] - by[k]
            lim = br[k] + r
            d2 = dx * dx + dy * dy
            if d2 < lim * lim:
                d = math.sqrt(d2) + 1e-9
                nx = dx / d
                ny = dy / d
                x[i] = bx[k] + nx * lim
                y[i] = by[k] + ny * lim
                vn = vx[i] * nx + vy[i] * ny
                if vn < 0.0:
                    vx[i] -= 2.0 * vn * nx
                    vy[i] -= 2.0 * vn * ny
                    if -vn > UMBRAL:
                        bg[k] += 1

        dx = x[i] - cx
        dy = y[i] - cy
        d = math.sqrt(dx * dx + dy * dy) + 1e-9
        nx = dx / d
        ny = dy / d
        # --- anillo interior con hueco (modo escape)
        if anillo:
            a = math.atan2(dy, dx)
            da = abs((a - gap_ang + math.pi) % (2.0 * math.pi) - math.pi)
            en_hueco = da < gap_half
            if zona[i] == 1:
                if en_hueco and d > rin + r:
                    zona[i] = 0
                    golpe[i] = 2
                elif (not en_hueco) and d + r > rin:
                    x[i] = cx + nx * (rin - r)
                    y[i] = cy + ny * (rin - r)
                    vn = vx[i] * nx + vy[i] * ny
                    if vn > 0.0:
                        vx[i] -= 2.0 * vn * nx
                        vy[i] -= 2.0 * vn * ny
            else:
                if en_hueco and d < rin - r:
                    zona[i] = 1
                elif (not en_hueco) and d - r < rin:
                    x[i] = cx + nx * (rin + r)
                    y[i] = cy + ny * (rin + r)
                    vn = vx[i] * nx + vy[i] * ny
                    if vn < 0.0:
                        vx[i] -= 2.0 * vn * nx
                        vy[i] -= 2.0 * vn * ny
        # --- pared exterior (choque elástico)
        if pared and d + r > R:
            x[i] = cx + nx * (R - r)
            y[i] = cy + ny * (R - r)
            vn = vx[i] * nx + vy[i] * ny
            if vn > 0.0:
                vx[i] -= 2.0 * vn * nx
                vy[i] -= 2.0 * vn * ny
                if vn > UMBRAL and golpe[i] == 0:
                    golpe[i] = 1
        sp = math.sqrt(vx[i] * vx[i] + vy[i] * vy[i])
        if sp > vmax:
            vx[i] *= vmax / sp
            vy[i] *= vmax / sp


# ============================================================================ dibujo
@njit(cache=True)
def pintar_bolas(canvas, x, y, cols, n, r):
    hh = canvas.shape[0]
    ww = canvas.shape[1]
    ri = int(r) + 2
    sombreado = r >= 3.0
    for i in range(n):
        cx = x[i]
        cy = y[i]
        x0 = int(cx) - ri
        x1 = int(cx) + ri + 1
        y0 = int(cy) - ri
        y1 = int(cy) + ri + 1
        if x1 <= 0 or y1 <= 0 or x0 >= ww or y0 >= hh:
            continue
        x0 = max(x0, 0)
        y0 = max(y0, 0)
        x1 = min(x1, ww)
        y1 = min(y1, hh)
        cr = float(cols[i, 0])
        cg = float(cols[i, 1])
        cb = float(cols[i, 2])
        for py in range(y0, y1):
            dy = py + 0.5 - cy
            for px in range(x0, x1):
                dx = px + 0.5 - cx
                d = math.sqrt(dx * dx + dy * dy)
                a = r + 0.5 - d
                if a <= 0.0:
                    continue
                if a > 1.0:
                    a = 1.0
                base = 1.0
                spec = 0.0
                if sombreado:
                    q = min(d / r, 1.0)
                    base = 0.6 + 0.4 * (1.0 - q * q)
                    hx = dx + 0.38 * r
                    hy = dy + 0.38 * r
                    h = 1.0 - math.sqrt(hx * hx + hy * hy) / (0.5 * r)
                    if h > 0.0:
                        spec = h * h * 0.75
                vr = min(cr * base + 255.0 * spec, 255.0)
                vg = min(cg * base + 255.0 * spec, 255.0)
                vb = min(cb * base + 255.0 * spec, 255.0)
                canvas[py, px, 0] = canvas[py, px, 0] * (1.0 - a) + vr * a
                canvas[py, px, 1] = canvas[py, px, 1] * (1.0 - a) + vg * a
                canvas[py, px, 2] = canvas[py, px, 2] * (1.0 - a) + vb * a


@njit(cache=True)
def pintar_chispas(img, x, y, cols, rad, vida, n):
    """Partículas con brillo aditivo; la intensidad baja con la vida (1 -> 0)."""
    hh = img.shape[0]
    ww = img.shape[1]
    for i in range(n):
        v = vida[i]
        if v <= 0.0:
            continue
        rr = rad[i]
        ri = int(rr) + 2
        x0 = max(int(x[i]) - ri, 0)
        x1 = min(int(x[i]) + ri + 1, ww)
        y0 = max(int(y[i]) - ri, 0)
        y1 = min(int(y[i]) + ri + 1, hh)
        for py in range(y0, y1):
            dy = py + 0.5 - y[i]
            for px in range(x0, x1):
                dx = px + 0.5 - x[i]
                a = rr + 0.5 - math.sqrt(dx * dx + dy * dy)
                if a <= 0.0:
                    continue
                if a > 1.0:
                    a = 1.0
                a *= v
                for c in range(3):
                    img[py, px, c] = min(img[py, px, c] + cols[i, c] * a, 255.0)


@njit(cache=True)
def anillo(img, cx, cy, rad, grosor, cr, cg, cb, alpha, con_hueco, gap_ang, gap_half):
    """Circunferencia con antialiasing; opcionalmente con un hueco centrado en gap_ang."""
    if alpha <= 0.0 or rad <= 0.0:
        return
    hh = img.shape[0]
    ww = img.shape[1]
    ext = rad + grosor * 0.5 + 1.0
    inn = rad - grosor * 0.5 - 1.0
    y0 = max(int(cy - ext), 0)
    y1 = min(int(cy + ext) + 1, hh)
    for py in range(y0, y1):
        dy = py + 0.5 - cy
        rem = ext * ext - dy * dy
        if rem <= 0.0:
            continue
        xo = math.sqrt(rem)
        xi = -1.0
        if inn > 0.0 and inn * inn - dy * dy > 0.0:
            xi = math.sqrt(inn * inn - dy * dy)
        xa = max(int(cx - xo), 0)
        xb = min(int(cx + xo) + 1, ww)
        for px in range(xa, xb):
            dx = px + 0.5 - cx
            if xi > 0.0 and abs(dx) < xi - 1.0:
                continue
            d = math.sqrt(dx * dx + dy * dy)
            cov = grosor * 0.5 + 0.5 - abs(d - rad)
            if cov <= 0.0:
                continue
            if cov > 1.0:
                cov = 1.0
            if con_hueco:
                an = math.atan2(dy, dx)
                da = abs((an - gap_ang + math.pi) % (2.0 * math.pi) - math.pi)
                if da < gap_half:
                    continue
            a = cov * alpha
            img[py, px, 0] = img[py, px, 0] * (1.0 - a) + cr * a
            img[py, px, 1] = img[py, px, 1] * (1.0 - a) + cg * a
            img[py, px, 2] = img[py, px, 2] * (1.0 - a) + cb * a


@njit(cache=True)
def disco(img, cx, cy, rad, cr, cg, cb, alpha):
    hh = img.shape[0]
    ww = img.shape[1]
    y0 = max(int(cy - rad - 1), 0)
    y1 = min(int(cy + rad + 2), hh)
    x0 = max(int(cx - rad - 1), 0)
    x1 = min(int(cx + rad + 2), ww)
    for py in range(y0, y1):
        dy = py + 0.5 - cy
        for px in range(x0, x1):
            dx = px + 0.5 - cx
            a = rad + 0.5 - math.sqrt(dx * dx + dy * dy)
            if a <= 0.0:
                continue
            if a > 1.0:
                a = 1.0
            a *= alpha
            img[py, px, 0] = img[py, px, 0] * (1.0 - a) + cr * a
            img[py, px, 1] = img[py, px, 1] * (1.0 - a) + cg * a
            img[py, px, 2] = img[py, px, 2] * (1.0 - a) + cb * a


_fuentes = {}


def fuente(tam):
    if tam not in _fuentes:
        for f in FUENTES:
            if os.path.exists(f):
                _fuentes[tam] = ImageFont.truetype(f, tam)
                break
        else:
            _fuentes[tam] = ImageFont.load_default()
    return _fuentes[tam]


def texto_rgba(txt, tam, color, borde=0, max_ancho=W - 60):
    while True:
        f = fuente(tam)
        x0, y0, x1, y1 = f.getbbox(txt, stroke_width=borde)
        if x1 - x0 + 4 <= max_ancho or tam <= 20:
            break
        tam -= 4
    img = Image.new("RGBA", (x1 - x0 + 4, y1 - y0 + 4), (0, 0, 0, 0))
    ImageDraw.Draw(img).text((2 - x0, 2 - y0), txt, font=f, fill=tuple(int(c) for c in color) + (255,),
                             stroke_width=borde, stroke_fill=(0, 0, 0, 255))
    return np.asarray(img)


def pegar(out, rgba, cx, top, alfa=1.0, centrado_v=False):
    h, w = rgba.shape[:2]
    x0 = int(cx - w / 2)
    top = int(top - h / 2) if centrado_v else int(top)
    if x0 < 0 or top < 0 or x0 + w > W or top + h > H or alfa <= 0:
        return
    reg = out[top:top + h, x0:x0 + w].astype(np.float32)
    a = rgba[..., 3:4].astype(np.float32) / 255.0 * alfa
    out[top:top + h, x0:x0 + w] = (reg * (1 - a) + rgba[..., :3] * a).astype(np.uint8)


def miles(n, sep):
    return f"{int(n):,}".replace(",", sep)


def color_paleta(nombre, s):
    s = float(np.clip(s, 0, 1))
    if nombre == "arcoiris":
        c = colorsys.hsv_to_rgb((0.62 - 0.75 * s) % 1.0, 0.75, 1.0)
        return tuple(int(v * 255) for v in c)
    p = PALETAS[nombre]
    f = s * (len(p) - 1)
    i = min(int(f), len(p) - 2)
    t = f - i
    return tuple(int(p[i][k] * (1 - t) + p[i + 1][k] * t) for k in range(3))


def mezclar(a, b, t):
    t = float(np.clip(t, 0, 1))
    return tuple(int(a[k] * (1 - t) + b[k] * t) for k in range(3))


# ============================================================================ audio
class Sonido:
    """Sonido suave tipo marimba (graves medios, sin saturar) + colchón de acordes."""
    ACORDES = [(0, (0, 4, 7)), (-3, (0, 3, 7)), (-7, (0, 4, 7)), (-5, (0, 4, 7))]  # C Am F G

    def __init__(self, dur, rng):
        self.dur = dur
        self.L = np.zeros(int(SR * (dur + 3)), np.float32)
        self.R = np.zeros_like(self.L)
        self.rng = rng
        self.cache = {}
        self.paso = 0
        self.ultimo = -1.0

    def _marimba(self, midi):
        if midi not in self.cache:
            f = 440.0 * 2 ** ((midi - 69) / 12)
            t = np.arange(int(SR * 1.1)) / SR
            w = (np.sin(2 * np.pi * f * t) * np.exp(-t * 5.0)
                 + 0.10 * np.sin(2 * np.pi * 4 * f * t) * np.exp(-t * 22.0)
                 + 0.05 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 12.0))
            w *= np.minimum(1, t / 0.006)          # ataque suave: sin "clic"
            self.cache[midi] = w.astype(np.float32)
        return self.cache[midi]

    def _sumar(self, t, onda, amp, pan):
        i = int(t * SR)
        j = min(i + len(onda), len(self.L))
        if i >= j or i < 0:
            return
        pan = float(np.clip(pan, -1, 1)) * 0.7
        self.L[i:j] += onda[:j - i] * amp * math.sqrt((1 - pan) / 2)
        self.R[i:j] += onda[:j - i] * amp * math.sqrt((1 + pan) / 2)

    def _notas_acorde(self, t):
        raiz, tonos = self.ACORDES[int(t / 4) % 4]
        notas = [60 + raiz + iv + 12 * o for o in range(2) for iv in tonos] + [72 + raiz + 12]
        return [m - 12 if m > 81 else m for m in notas]

    def nota(self, t, pan, amp=0.30, minimo=1 / 12):
        """Arpegio sobre C-Am-F-G (cambia cada 4 s). Como mucho ~12 notas por segundo."""
        if t - self.ultimo < minimo:
            return
        self.ultimo = t
        notas = self._notas_acorde(t)
        ciclo = notas + notas[-2:0:-1]
        midi = ciclo[self.paso % len(ciclo)]
        self.paso += 1
        self._sumar(t, self._marimba(midi), amp * self.rng.uniform(0.8, 1.0), pan)

    def _ruido_grave(self, n, ventana):
        ruido = self.rng.standard_normal(n).astype(np.float32)
        return np.convolve(ruido, np.ones(ventana) / math.sqrt(ventana), mode="same")

    def rotura(self, t, pan, amp=0.6):
        """Pared que se rompe: golpe grave + crujido corto + cascada de notas."""
        d = np.arange(int(SR * 0.7)) / SR
        f = 45 + 50 * np.exp(-d * 18)
        golpe = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-d * 9)
        cruj = self._ruido_grave(len(d), 10) * np.exp(-d * 28) * 0.25
        self._sumar(t, (golpe + cruj).astype(np.float32), amp, pan)
        notas = self._notas_acorde(t)
        for k, m in enumerate(sorted(notas, reverse=True)[:5]):
            self._sumar(t + 0.03 + 0.045 * k, self._marimba(m), 0.16, pan + self.rng.uniform(-.3, .3))

    def pop(self, t, pan, amp=0.5):
        """Bomba pequeña: 'blop' descendente."""
        d = np.arange(int(SR * 0.35)) / SR
        f = 120 + 260 * np.exp(-d * 25)
        onda = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-d * 14) * np.minimum(1, d / 0.004)
        self._sumar(t, onda.astype(np.float32), amp, pan)
        self._sumar(t + 0.02, self._marimba(self._notas_acorde(t)[-1]), 0.18, pan)

    def explosion(self, t):
        d = np.arange(int(SR * 2.5)) / SR
        f = 32 + 60 * np.exp(-d * 4)
        boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-d * 2.2)
        ruido = self._ruido_grave(len(d), 60) * np.exp(-d * 3.5) * 0.35
        self._sumar(t, (boom + ruido).astype(np.float32), 0.9, 0)
        self.acorde(t + 0.08, 0.2)

    def acorde(self, t, amp=0.22):
        for k, m in enumerate(self._notas_acorde(t)):
            self._sumar(t + 0.07 * k, self._marimba(m), amp, -0.6 + 0.24 * k)

    def _colchon(self, n):
        """Acordes muy suaves de fondo (seno grave) para que el conjunto suene musical."""
        t = np.arange(n) / SR
        L = np.zeros(n, np.float32)
        for seg in range(int(n / SR / 4) + 1):
            raiz, tonos = self.ACORDES[seg % 4]
            i0, i1 = int(seg * 4 * SR), min(int((seg * 4 + 4.5) * SR), n)
            if i0 >= n:
                break
            tt = t[i0:i1] - seg * 4
            env = np.minimum(1, tt / 0.6) * np.minimum(1, (4.5 - tt) / 0.6)
            for iv in tonos:
                fr = 440.0 * 2 ** ((48 + raiz + iv - 69) / 12)
                L[i0:i1] += (np.sin(2 * np.pi * fr * tt) * env * 0.035).astype(np.float32)
        return L

    def guardar(self, ruta):
        n = len(self.L)
        pad = self._colchon(n)
        canales = []
        for canal, esc in ((self.L, 1.0), (self.R, 1.09)):
            c = canal + pad
            rev = np.zeros_like(c)
            for dl, g in ((0.029, .20), (0.041, .18), (0.053, .16), (0.067, .14), (0.089, .11),
                          (0.113, .09), (0.151, .07), (0.197, .05), (0.263, .035)):
                k = int(dl * esc * SR)
                rev[k:] += c[:-k] * g
            c = c + lfilter([1.0], [1.0, -0.55], rev) * 0.35          # reverb suave y oscura
            b, a = [0.28], [1.0, -0.72]                                # paso bajo ~ 6 kHz: quita lo chillón
            canales.append(lfilter(b, a, c))
        st = np.stack(canales, 1)
        rms = math.sqrt(float(np.mean(st ** 2))) + 1e-9
        st *= 0.085 / rms                                              # ~ -21 dBFS de media
        lim = 0.55                                                     # limitador suave de picos
        mag = np.abs(st)
        st = np.where(mag > lim, np.sign(st) * (lim + 0.4 * np.tanh((mag - lim) / 0.4)), st)
        with wave.open(ruta, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes((np.clip(st, -1, 1) * 32767).astype(np.int16).tobytes())


# ============================================================================ efectos
class Efectos:
    """Chispas/esquirlas, ondas expansivas, destello, temblor y textos emergentes."""

    def __init__(self, rng, maxp=12000):
        self.rng = rng
        self.maxp = maxp
        self.x = np.zeros(maxp); self.y = np.zeros(maxp)
        self.vx = np.zeros(maxp); self.vy = np.zeros(maxp)
        self.col = np.zeros((maxp, 3)); self.rad = np.zeros(maxp)
        self.vida = np.zeros(maxp); self.dec = np.zeros(maxp); self.gr = np.zeros(maxp)
        self.n = 0
        self.ondas = []
        self.textos = []
        self.flash = 0.0
        self.temblor = 0.0

    def chispas(self, cx, cy, k, color, vel=(150, 700), rad=(1.5, 3.5), vida=(0.4, 1.0),
                ang=None, abertura=math.pi, grav=1.0):
        k = min(int(k), self.maxp - self.n)
        if k <= 0:
            return
        rng = self.rng
        s = slice(self.n, self.n + k)
        a = rng.uniform(-math.pi, math.pi, k) if ang is None else ang + rng.uniform(-abertura, abertura, k)
        sp = rng.uniform(vel[0], vel[1], k)
        self.x[s] = cx; self.y[s] = cy
        self.vx[s] = np.cos(a) * sp; self.vy[s] = np.sin(a) * sp
        c = np.array(color, float)[None, :] * rng.uniform(0.8, 1.15, (k, 1)) + rng.uniform(0, 50, (k, 1))
        self.col[s] = np.clip(c, 0, 255)
        self.rad[s] = rng.uniform(rad[0], rad[1], k)
        self.vida[s] = 1.0
        self.dec[s] = 1.0 / rng.uniform(vida[0], vida[1], k)
        self.gr[s] = grav
        self.n += k

    def onda(self, cx, cy, t, radmax, color, dur=0.6, grosor=10.0):
        self.ondas.append((cx, cy, t, dur, radmax, color, grosor))

    def texto(self, rgba, cx, cy, t, dur=0.9):
        self.textos.append((rgba, cx, cy, t, dur))

    def actualizar(self, dt):
        n = self.n
        if n:
            self.vy[:n] += self.gr[:n] * GRAV * dt
            self.vx[:n] *= 0.985; self.vy[:n] *= 0.985
            self.x[:n] += self.vx[:n] * dt; self.y[:n] += self.vy[:n] * dt
            self.vida[:n] -= self.dec[:n] * dt
            vivas = np.flatnonzero(self.vida[:n] > 0)
            m = len(vivas)
            if m < n:
                for arr in (self.x, self.y, self.vx, self.vy, self.col, self.rad, self.vida, self.dec, self.gr):
                    arr[:m] = arr[vivas]
                self.n = m
        self.flash *= 0.84
        self.temblor *= 0.86

    def dibujar(self, img, t):
        if self.n:
            pintar_chispas(img, self.x, self.y, self.col, self.rad, self.vida, self.n)
        vivas = []
        for o in self.ondas:
            cx, cy, t0, dur, radmax, color, grosor = o
            k = (t - t0) / dur
            if k >= 1:
                continue
            vivas.append(o)
            rad = radmax * (1 - (1 - k) ** 3)
            anillo(img, cx, cy, rad, grosor * (1 - k) + 1.5, float(color[0]), float(color[1]),
                   float(color[2]), 0.85 * (1 - k), False, 0.0, 0.0)
        self.ondas = vivas
        if self.flash > 0.01:
            np.minimum(img + 255.0 * self.flash, 255.0, out=img)

    def dibujar_textos(self, out, t):
        vivos = []
        for o in self.textos:
            rgba, cx, cy, t0, dur = o
            k = (t - t0) / dur
            if k >= 1:
                continue
            vivos.append(o)
            alfa = min(1.0, k * 8) * (1 - k ** 2)
            pegar(out, rgba, cx, cy - 60 * k, alfa, centrado_v=True)
        self.textos = vivos


# ============================================================================ arena
class Arena:
    """Un círculo con sus bolas. Cada arena tiene su propia rejilla y su propio tamaño de bola."""

    def __init__(self, cx, cy, R, maxn, r_min, rng, fill=0.30):
        self.cx, self.cy, self.R = float(cx), float(cy), float(R)
        self.rng, self.r_min, self.fill, self.maxn = rng, float(r_min), fill, int(maxn)
        self.g = GRAV * R / 460.0
        m = self.maxn
        self.x = np.zeros(m); self.y = np.zeros(m); self.vx = np.zeros(m); self.vy = np.zeros(m)
        self.golpe = np.zeros(m, np.int8); self.zona = np.zeros(m, np.int8)
        self.equipo = np.zeros(m, np.int16); self.cols = np.zeros((m, 3), np.uint8)
        cs = 2 * self.r_min
        gw = int((2 * R + 2 * cs) / cs) + 2
        self.cabeza = np.full(gw * gw, -1, np.int64)
        self.sig = np.full(m, -1, np.int64)
        self.n = 0
        self.r = 30.0
        self.r_fijo = None
        self.pared = True
        self.colisiones = True
        self.explotada = False
        self.t_expl = 0.0
        self.anillo = False
        self.rin = 0.42 * R
        self.gap_ang = 0.0
        self.gap_half = 0.34
        self.bx = np.zeros(8); self.by = np.zeros(8); self.br = np.zeros(8)
        self.bg = np.zeros(8, np.int64); self.nb = 0
        self.color_pared = (255, 255, 255)
        self.grieta = None           # (t, ángulo) de la última rotura, para dibujar el hueco
        # pared con vida (modos rompe / suma_vs_mult)
        self.hp = 0; self.hp_max = 0; self.roturas = 0; self.ema = 1.5

    # ---- tamaño de bola: llena ~30 % del círculo, entre r_min y un máximo
    def radio_para(self, n):
        return float(np.clip(self.R * math.sqrt(self.fill / max(n, 1)), self.r_min, self.R * 0.065))

    def radio(self):
        return self.r_fijo if self.r_fijo else self.radio_para(self.n)

    def nueva(self, px, py, pvx, pvy, color, eq=0, z=0):
        if self.n >= self.maxn:
            return
        i = self.n
        self.x[i], self.y[i], self.vx[i], self.vy[i] = px, py, pvx, pvy
        self.cols[i] = color
        self.equipo[i] = eq
        self.zona[i] = z
        self.n += 1

    def paso(self):
        n = self.n
        self.golpe[:n] = 0
        self.bg[:] = 0
        self.r = self.radio()
        dt = 1.0 / (FPS * SUB)
        vmax = 2800.0 * self.R / 460.0
        iters = 2 if self.colisiones else 0
        for _ in range(SUB):
            fisica(self.x, self.y, self.vx, self.vy, self.golpe, self.zona, n, self.r, dt, 0.0, self.g,
                   self.cx, self.cy, self.R, self.pared, 0.9, iters, self.cabeza, self.sig,
                   self.anillo, self.rin, self.gap_ang, self.gap_half,
                   self.bx, self.by, self.br, self.bg, self.nb, vmax)

    def mantener_energia(self):
        """Repone poco a poco la energía que se pierde en los choques entre bolas.

        Usa energía total (cinética + potencial), no la velocidad, para que una bola
        sola siga botando hasta la misma altura sin acelerones raros arriba del todo."""
        n = self.n
        if self.explotada or n == 0:
            return
        vx, vy = self.vx[:n], self.vy[:n]
        # 1) Frena el giro de conjunto. Sin esto, con miles de bolas la masa entera acaba
        #    dando vueltas pegada a la pared (efecto centrifugadora) en vez de caer.
        if n >= 30:
            rx, ry = self.x[:n] - self.cx, self.y[:n] - self.cy
            w = float(np.sum(rx * vy - ry * vx) / (np.sum(rx * rx + ry * ry) + 1e-9))
            k = 0.06 * min(1.0, (math.log10(n) - 1.4) / 1.5)
            vx += k * w * ry
            vy -= k * w * rx
        # 2) Repone la energía perdida con empujones aleatorios (como calor), no escalando
        #    las velocidades: así no se amplifica ningún movimiento de conjunto.
        ke = 0.5 * (vx * vx + vy * vy)
        h = (self.cy + self.R) - self.y[:n]
        E = float(np.mean(ke + self.g * h))
        obj = self.g * self.R * float(np.interp(math.log10(n), [0, 1, 2, 3, 4.5], [1.75, 1.65, 1.55, 1.48, 1.42]))   # más energía: la masa no se queda quieta abajo
        if E < obj:
            golpe = math.sqrt(2 * (obj - E) * 0.2)
            a = self.rng.uniform(0, 2 * math.pi, n)
            vx += np.cos(a) * golpe
            vy += np.sin(a) * golpe
        elif E > obj * 1.25:
            KE = float(np.mean(ke))
            if KE > 1:
                f = math.sqrt(max((KE - (E - obj) * 0.05) / KE, 0.97))
                vx *= f
                vy *= f

    def golpes(self):
        return np.flatnonzero(self.golpe[:self.n] == 1)

    def _dentro(self, px, py, r):
        dx, dy = px - self.cx, py - self.cy
        d = np.hypot(dx, dy) + 1e-9
        k = np.minimum(1.0, (self.R - r - 1) / d)
        return self.cx + dx * k, self.cy + dy * k

    def nacer_de(self, p, color, eq=None):
        """Bola nueva justo donde la bola p ha chocado, hacia dentro y con la velocidad del rebote."""
        r = self.radio_para(self.n + 1)
        dx, dy = self.x[p] - self.cx, self.y[p] - self.cy
        d = math.hypot(dx, dy) + 1e-9
        px, py = self.x[p] - dx / d * 2.2 * r, self.y[p] - dy / d * 2.2 * r
        a = math.atan2(self.vy[p], self.vx[p]) + self.rng.uniform(-0.6, 0.6)
        sp = max(math.hypot(self.vx[p], self.vy[p]), 0.8 * math.sqrt(self.g * self.R))
        self.nueva(px, py, math.cos(a) * sp, math.sin(a) * sp, color,
                   int(self.equipo[p]) if eq is None else eq, int(self.zona[p]))

    def duplicar(self):
        """x2: cada bola crea una gemela pegada a ella (mismo color, velocidad algo girada)."""
        n0 = self.n
        k = min(n0, self.maxn - n0)
        if k <= 0:
            return
        rng = self.rng
        r = self.radio_para(n0 + k)
        a = rng.uniform(0, 2 * math.pi, k)
        px, py = self._dentro(self.x[:k] + np.cos(a) * 2 * r, self.y[:k] + np.sin(a) * 2 * r, r)
        giro = rng.uniform(-0.5, 0.5, k)
        vx, vy = self.vx[:k], self.vy[:k]
        s = slice(n0, n0 + k)
        self.x[s], self.y[s] = px, py
        self.vx[s] = vx * np.cos(giro) - vy * np.sin(giro) + np.cos(a) * 120
        self.vy[s] = vx * np.sin(giro) + vy * np.cos(giro) + np.sin(a) * 120
        self.cols[s] = self.cols[:k]
        self.equipo[s] = self.equipo[:k]
        self.zona[s] = self.zona[:k]
        self.n += k

    def rafaga(self, k, ccx, ccy, rd, colores, dirx=None, diry=None, vel=(250, 650)):
        """k bolas nuevas repartidas en un disco de radio rd; salen hacia (dirx, diry) o en abanico."""
        k = min(int(k), self.maxn - self.n)
        if k <= 0:
            return
        rng = self.rng
        r = self.radio_para(self.n + k)
        a = rng.uniform(0, 2 * math.pi, k)
        rr = rd * np.sqrt(rng.uniform(0, 1, k))
        px, py = self._dentro(ccx + np.cos(a) * rr, ccy + np.sin(a) * rr, r)
        sp = rng.uniform(vel[0], vel[1], k) * self.R / 460
        if dirx is None:
            ux, uy = np.cos(a), np.sin(a)
        else:
            dsp = rng.uniform(-0.7, 0.7, k)
            base = math.atan2(diry, dirx)
            ux, uy = np.cos(base + dsp), np.sin(base + dsp)
        s = slice(self.n, self.n + k)
        self.x[s], self.y[s] = px, py
        self.vx[s], self.vy[s] = ux * sp, uy * sp
        self.cols[s] = colores(k)
        self.equipo[s] = 0
        self.zona[s] = 0
        self.n += k

    def empujon(self, px, py, radio, fuerza):
        """Onda expansiva: aparta las bolas cercanas a (px, py)."""
        n = self.n
        dx, dy = self.x[:n] - px, self.y[:n] - py
        d = np.hypot(dx, dy) + 1e-6
        m = d < radio
        k = fuerza * (1 - d[m] / radio) * self.R / 460
        self.vx[:n][m] += dx[m] / d[m] * k
        self.vy[:n][m] += dy[m] / d[m] * k

    def explotar(self, t):
        """Final: la pared desaparece y todas las bolas salen disparadas hacia fuera."""
        n = self.n
        self.pared = False
        self.anillo = False
        self.colisiones = False
        self.explotada = True
        self.t_expl = t
        self.nb = 0
        dx, dy = self.x[:n] - self.cx, self.y[:n] - self.cy
        d = np.hypot(dx, dy) + 1e-9
        k = self.rng.uniform(350, 950, n) * self.R / 460
        self.vx[:n] += dx / d * k
        self.vy[:n] += dy / d * k - 250 * self.R / 460

    def punto_pared(self, ang):
        return self.cx + math.cos(ang) * self.R, self.cy + math.sin(ang) * self.R

    def dibujar(self, img, t):
        alfa = 0.9 if not self.explotada else max(0.0, 0.9 - (t - self.t_expl) * 4)
        hueco, ga, gh = False, 0.0, 0.0
        if self.grieta is not None and t - self.grieta[0] < 0.45:
            hueco, ga, gh = True, self.grieta[1], 0.32 * (1 - (t - self.grieta[0]) / 0.45)
        c = self.color_pared
        anillo(img, self.cx, self.cy, self.R, 4.0, float(c[0]), float(c[1]), float(c[2]), alfa, hueco, ga, gh)
        if self.anillo:
            anillo(img, self.cx, self.cy, self.rin, 6.0, 255.0, 255.0, 255.0, 0.95, True,
                   self.gap_ang, self.gap_half)


# ============================================================================ escenas
class Escena:
    def __init__(self, cfg, rng, son, fx):
        self.cfg, self.rng, self.son, self.fx = cfg, rng, son, fx
        self.idioma = cfg.get("idioma", "en")
        self.tx = TEXTOS[self.idioma]
        self.dur = float(cfg.get("duracion", 62))
        self.cap = int(cfg.get("cap", 20000))
        self.r_min = float(cfg.get("r_min", 2.4))
        self.paleta = cfg.get("paleta", "arcoiris")
        self.t0 = 0.8                     # ~1 s con una sola bola para enganchar
        self.t_fin = self.dur - 3.5       # momento del final (explosión / ganador)
        self.arenas = []
        self.img_titulo = None
        self.img_usuario = texto_rgba(cfg.get("usuario", "@tucanal"), 40, (150, 150, 150))

    def color(self, n):
        return color_paleta(self.paleta, math.log(n + 1) / math.log(max(self.cap, 2)))

    def n_total(self):
        return sum(a.n for a in self.arenas)

    def pre(self, t):
        pass

    def logica(self, t):
        pass

    def dibujar(self, img, t):
        for a in self.arenas:
            a.dibujar(img, t)

    def hud(self, out, t):
        if self.img_titulo is not None:
            pegar(out, self.img_titulo, W / 2, 130)
        a = self.arenas[-1]
        pegar(out, self.img_usuario, W / 2, int(a.cy + a.R + 45))

    def contador(self, out, n, color, y=215, tam=130):
        pegar(out, texto_rgba(miles(n, self.tx["sep"]), tam, color), W / 2, y)

    def sonar_golpes(self, a, hits, t):
        if len(hits) and not a.explotada:
            amp = 0.32 if a.n < 60 else 0.22
            self.son.nota(t, (a.x[hits[0]] - W / 2) / (W / 2), amp)

    def explotar(self, a, t):
        a.explotar(t)
        fx = self.fx
        ang = self.rng.uniform(0, 2 * math.pi, 220)
        fx.chispas(a.cx + np.cos(ang) * a.R, a.cy + np.sin(ang) * a.R, 220, a.color_pared,
                   vel=(200, 1100), rad=(1.5, 3.5), vida=(0.6, 1.4))
        fx.onda(a.cx, a.cy, t, a.R * 1.9, (255, 255, 255), dur=0.8, grosor=14)
        fx.flash = 0.45
        fx.temblor = 22
        self.son.explosion(t)

    # pared con vida: devuelve el ángulo donde se rompe, o None
    def golpear_pared(self, a, hits, T):
        a.ema = 0.97 * a.ema + 0.03 * len(hits) * FPS
        if not len(hits):
            return None
        a.hp -= len(hits)
        if a.hp > 0:
            return None
        p = hits[-1]
        return math.atan2(a.y[p] - a.cy, a.x[p] - a.cx)

    def nueva_vida(self, a, t, roturas_max, crecimiento):
        """Vida de la pared para la siguiente rotura: choques esperados en el tiempo que toca.

        Se recalcula con el tiempo que queda, así si va atrasado las paredes salen más
        débiles y si va adelantado, más fuertes. 'crecimiento' estima cuánto suben los
        choques por segundo tras la rotura (más bolas = más choques)."""
        restantes = max(roturas_max - a.roturas, 1)
        T = max(self.t_fin - 1.2 - t, 0.6) / restantes
        a.hp = a.hp_max = max(3, int(round(a.ema * crecimiento * T)))

    def efecto_rotura(self, a, ang, t, texto, color_txt):
        fx = self.fx
        wx, wy = a.punto_pared(ang)
        fx.chispas(wx, wy, 90, a.color_pared, vel=(250, 1000), rad=(1.5, 4.0), vida=(0.5, 1.1),
                   ang=ang, abertura=1.2)
        fx.chispas(wx, wy, 40, (255, 255, 255), vel=(100, 500), rad=(1, 2.5), vida=(0.3, 0.6))
        fx.onda(wx, wy, t, a.R * 0.6, a.color_pared, dur=0.45, grosor=8)
        fx.flash = max(fx.flash, 0.1)
        fx.temblor = max(fx.temblor, 10)
        fx.texto(texto_rgba(texto, 150, color_txt, borde=6), a.cx, a.cy, t)
        a.grieta = (t, ang)
        a.empujon(wx, wy, a.R * 0.8, 500)
        self.son.rotura(t, (wx - W / 2) / (W / 2))

    def color_pared_vida(self, a, base):
        """La pared se va poniendo roja según pierde vida."""
        dano = 1 - max(a.hp, 0) / max(a.hp_max, 1)
        return mezclar(base, (255, 40, 40), dano * 0.85)


class Multiplica(Escena):
    def __init__(self, *args):
        super().__init__(*args)
        a = Arena(CX, CY, R0, self.cap + 64, self.r_min, self.rng)
        a.nueva(CX + 40, CY - 60, 520, -200, self.color(0))
        self.arenas = [a]
        self.img_titulo = texto_rgba(self.tx["multiplica"].format(cap=miles(self.cap, self.tx["sep"])),
                                     62, (255, 255, 255))

    def logica(self, t):
        a = self.arenas[0]
        if a.explotada:
            return
        if t >= self.t_fin:
            self.explotar(a, t)
            return
        hits = a.golpes()
        if t >= self.t0 and a.n < self.cap and len(hits):
            # ritmo objetivo (para llegar al tope justo antes del final), pero cada bola
            # nueva sale de un choque real: si no hay choques, no nace nada.
            s = min(1.0, (t - self.t0) / (self.t_fin - self.t0 - 1.5)) ** 0.9
            objetivo = int(self.cap ** s) + 1
            k = min(objetivo - a.n, len(hits), self.cap - a.n)
            for p in self.rng.permutation(hits)[:max(k, 0)]:
                c = self.color(a.n)
                a.nacer_de(p, c)
                if a.n < 400:
                    self.fx.chispas(a.x[p], a.y[p], 6, c, vel=(80, 320), rad=(1.2, 2.5), vida=(0.25, 0.5))
        self.sonar_golpes(a, hits, t)

    def hud(self, out, t):
        super().hud(out, t)
        a = self.arenas[0]
        self.contador(out, a.n, self.color(a.n))


class Batalla(Escena):
    def __init__(self, *args):
        super().__init__(*args)
        self.t_fin = self.dur - 5.0
        a = Arena(CX, CY, R0, self.cap + 64, self.r_min, self.rng)
        for k in range(4):
            an = k * math.pi / 2 + 0.4
            a.nueva(CX + math.cos(an) * 150, CY + math.sin(an) * 150,
                    math.cos(an + 1.6) * 600, math.sin(an + 1.6) * 600, EQUIPOS[k][0], k)
        self.arenas = [a]
        self.img_titulo = texto_rgba(self.tx["batalla"], 62, (255, 255, 255))
        self.frec = self.rng.uniform(0.15, 0.45, 4)
        self.fases = self.rng.uniform(0, 2 * math.pi, 4)
        self.img_ganador = None

    def logica(self, t):
        a = self.arenas[0]
        hits = a.golpes()
        if t >= self.t_fin:
            if self.img_ganador is None:
                cuentas = np.bincount(a.equipo[:a.n], minlength=4)
                g = int(np.argmax(cuentas))
                nombre = EQUIPOS[g][1] if self.idioma == "en" else EQUIPOS[g][2]
                self.img_ganador = texto_rgba(self.tx["gana"].format(nombre=nombre), 120, EQUIPOS[g][0], borde=8)
                self.fx.chispas(CX, CY, 400, EQUIPOS[g][0], vel=(300, 1400), rad=(2, 5), vida=(1.0, 2.0))
                self.fx.onda(CX, CY, t, R0 * 1.6, EQUIPOS[g][0], dur=0.9, grosor=16)
                self.fx.flash = 0.3
                perdedor = a.equipo[:a.n] != g
                a.cols[:a.n][perdedor] = (a.cols[:a.n][perdedor] * 0.3).astype(np.uint8)
                self.son.acorde(t, 0.3)
            return
        if t >= self.t0 and a.n < self.cap and len(hits):
            s = min(1.0, (t - self.t0) / (self.t_fin - self.t0 - 1.5)) ** 0.9
            k = min(int(self.cap ** s) + 4 - a.n, len(hits), self.cap - a.n)
            if k > 0:
                cuentas = np.bincount(a.equipo[:a.n], minlength=4).astype(float)
                suerte = np.exp(1.6 * np.sin(t * self.frec + self.fases))    # el líder va cambiando
                peso = suerte / np.sqrt(np.maximum(cuentas, 1))               # frena la bola de nieve
                p_ = peso[a.equipo[hits]]
                for p in self.rng.choice(hits, size=k, replace=False, p=p_ / p_.sum()):
                    a.nacer_de(p, EQUIPOS[a.equipo[p]][0])
        self.sonar_golpes(a, hits, t)

    def hud(self, out, t):
        super().hud(out, t)
        a = self.arenas[0]
        cuentas = np.bincount(a.equipo[:a.n], minlength=4)
        for k in range(4):
            pegar(out, texto_rgba(miles(cuentas[k], self.tx["sep"]), 70, EQUIPOS[k][0], max_ancho=W / 4 - 10),
                  W * (k + 0.5) / 4, 250)
        if self.img_ganador is not None:
            pegar(out, self.img_ganador, W / 2, int(CY - 70))


class Escape(Escena):
    def __init__(self, *args):
        super().__init__(*args)
        a = Arena(CX, CY, R0, self.cap + 64, self.r_min, self.rng)
        a.anillo = True
        a.nueva(CX + 20, CY - 30, 380, -150, self.color(0), 0, 1)
        self.arenas = [a]
        self.img_titulo = texto_rgba(self.tx["escape"], 62, (255, 255, 255))

    def pre(self, t):
        a = self.arenas[0]
        a.gap_ang = (t * 1.7) % (2 * math.pi) - math.pi
        if not a.explotada:
            # tamaño de bola según lo lleno que esté el anillo interior (más pequeño que el exterior)
            n_in = int(np.count_nonzero(a.zona[:a.n] == 1))
            # hueco ancho al principio (para que la primera bola escape pronto) y más estrecho después
            base = float(np.interp(math.log10(max(n_in, 1)), [0, 1.5, 3], [0.6, 0.4, 0.3]))
            s = min(1.0, max(t - self.t0, 0) / (self.t_fin - self.t0 - 1.5))
            objetivo = self.cap ** s
            a.gap_half = float(np.clip(base * (objetivo / max(a.n, 1)) ** 0.5, 0.06, 0.6))
            a.r_fijo = float(np.clip(min(a.R * math.sqrt(a.fill / max(a.n, 1)),
                                         a.rin * math.sqrt(0.38 / max(n_in, 1))), a.r_min, a.R * 0.05))

    def logica(self, t):
        a = self.arenas[0]
        if a.explotada:
            return
        if t >= self.t_fin:
            self.explotar(a, t)
            return
        escapes = np.flatnonzero(a.golpe[:a.n] == 2)
        for p in escapes:
            c = self.color(a.n)
            self.fx.chispas(a.x[p], a.y[p], 8, a.cols[p], vel=(100, 400), rad=(1.2, 2.5), vida=(0.3, 0.6))
            for _ in range(2):
                if a.n >= self.cap:
                    break
                an = self.rng.uniform(0, 2 * math.pi)
                sp = self.rng.uniform(300, 600)
                a.nueva(CX + math.cos(an) * 6, CY + math.sin(an) * 6, math.cos(an) * sp, math.sin(an) * sp, c, 0, 1)
        if len(escapes):
            self.son.nota(t, (a.x[escapes[0]] - CX) / R0, 0.32)

    def hud(self, out, t):
        super().hud(out, t)
        a = self.arenas[0]
        self.contador(out, a.n, self.color(a.n))


class Rompe(Escena):
    """La pared tiene vida. Cada choque le quita 1; al romperse explota y las bolas se duplican."""
    COLORES = [(255, 255, 255), (120, 220, 255), (150, 255, 160), (255, 230, 120), (255, 160, 230),
               (190, 160, 255)]

    def __init__(self, *args):
        super().__init__(*args)
        self.roturas_max = max(4, int(round(math.log2(self.cap))))
        self.T = (self.t_fin - self.t0) / (self.roturas_max + 0.4)
        a = Arena(CX, CY, R0, 2 ** self.roturas_max + 64, self.r_min, self.rng)
        a.nueva(CX + 40, CY - 60, 520, -200, self.color(0))
        a.hp = a.hp_max = 3
        self.arenas = [a]
        self.img_titulo = texto_rgba(self.tx["rompe"], 62, (255, 255, 255))

    def base(self, a):
        return self.COLORES[a.roturas % len(self.COLORES)]

    def logica(self, t):
        a = self.arenas[0]
        if a.explotada:
            return
        if t >= self.t_fin:
            self.explotar(a, t)
            return
        hits = a.golpes()
        if t >= self.t0 and a.roturas < self.roturas_max:
            ang = self.golpear_pared(a, hits, self.T)
            if ang is not None:
                a.roturas += 1
                a.duplicar()
                self.nueva_vida(a, t, self.roturas_max, 1.7)
                a.color_pared = self.base(a)
                self.efecto_rotura(a, ang, t, "\u00d72", (255, 255, 255))
        a.color_pared = self.color_pared_vida(a, self.base(a))
        self.sonar_golpes(a, hits, t)

    def hud(self, out, t):
        super().hud(out, t)
        a = self.arenas[0]
        self.contador(out, a.n, self.color(a.n))
        if not a.explotada and a.roturas < self.roturas_max:
            pegar(out, texto_rgba(self.tx["pared"].format(hp=max(a.hp, 0)), 52, a.color_pared, borde=3),
                  W / 2, 430)


class SumaVsMult(Escena):
    """Arriba: cada rotura de pared = +SUMA bolas. Abajo: cada rotura = x2."""
    C_SUMA = (70, 200, 255)
    C_MULT = (255, 120, 60)

    def __init__(self, *args):
        super().__init__(*args)
        self.t_fin = self.dur - 5.0
        self.suma = int(self.cfg.get("suma", 1000))
        # número de roturas justo para que x2 adelante a +suma en la última (2^k > suma*k + 1)
        self.roturas_max = next(k for k in range(1, 30) if 2 ** k > self.suma * k + 1)
        self.T = (self.t_fin - self.t0) / (self.roturas_max + 0.4)
        Rr = 330
        arr = Arena(CX, 560, Rr, self.suma * (self.roturas_max + 1) + 64, 2.0, self.rng)
        aba = Arena(CX, 1330, Rr, 2 ** (self.roturas_max + 1) + 64, 2.0, self.rng)
        for a, c, vx0 in ((arr, self.C_SUMA, 420), (aba, self.C_MULT, -420)):
            a.nueva(a.cx + 30, a.cy - 40, vx0, -150, c)
            a.hp = a.hp_max = 3
            a.base = c
        self.arenas = [arr, aba]
        txt = self.tx["suma_vs_mult"].format(suma=miles(self.suma, self.tx["sep"]))
        self.img_titulo = texto_rgba(txt, 58, (255, 255, 255))
        self.img_reglas = [texto_rgba("+" + miles(self.suma, self.tx["sep"]), 64, self.C_SUMA, max_ancho=200),
                           texto_rgba("\u00d72", 80, self.C_MULT, max_ancho=200)]
        self.ganador = None

    def colores(self, base):
        def f(k):
            return np.clip(np.array(base)[None, :] + self.rng.integers(-35, 36, (k, 3)), 0, 255).astype(np.uint8)
        return f

    def logica(self, t):
        arr, aba = self.arenas
        if t >= self.t_fin and self.ganador is None:
            self.ganador = int(np.argmax([arr.n, aba.n]))
            g = self.arenas[self.ganador]
            perd = self.arenas[1 - self.ganador]
            perd.cols[:perd.n] = (perd.cols[:perd.n] * 0.3).astype(np.uint8)
            self.explotar(g, t)
            return
        for lado, a in enumerate(self.arenas):
            hits = a.golpes()
            if self.ganador is None and t >= self.t0 and a.roturas < self.roturas_max:
                ang = self.golpear_pared(a, hits, self.T)
                if ang is not None:
                    a.roturas += 1
                    n0 = a.n
                    if lado == 0:
                        wx, wy = a.punto_pared(ang)
                        rd = min(a.R * 0.45, math.sqrt(self.suma) * a.radio_para(n0 + self.suma) * 1.5)
                        a.rafaga(self.suma, wx - math.cos(ang) * (rd + 8), wy - math.sin(ang) * (rd + 8), rd,
                                 self.colores(a.base), dirx=-math.cos(ang), diry=-math.sin(ang))
                        txt = "+" + miles(self.suma, self.tx["sep"])
                    else:
                        a.duplicar()
                        txt = "\u00d72"
                    self.nueva_vida(a, t, self.roturas_max, (a.n / max(n0, 1)) ** 0.85)
                    a.color_pared = a.base
                    self.efecto_rotura(a, ang, t, txt, a.base)
                a.color_pared = self.color_pared_vida(a, a.base)
            elif not a.explotada:
                a.color_pared = a.base
            self.sonar_golpes(a, hits, t)

    def hud(self, out, t):
        pegar(out, self.img_titulo, W / 2, 40)
        for lado, a in enumerate(self.arenas):
            atenuado = self.ganador is not None and self.ganador != lado
            alfa = 0.35 if atenuado else 1.0
            pegar(out, self.img_reglas[lado], 105, a.cy - 40, alfa, centrado_v=True)
            if self.ganador is None and a.roturas < self.roturas_max:
                pegar(out, texto_rgba(str(max(a.hp, 0)), 40, a.color_pared, borde=3, max_ancho=200),
                      105, a.cy + 30, 1.0, centrado_v=True)
            pegar(out, texto_rgba(miles(a.n, self.tx["sep"]), 64, a.base, borde=3, max_ancho=205),
                  W - 105, a.cy, alfa, centrado_v=True)
        if self.ganador is not None:
            g = self.arenas[self.ganador]
            txt = self.tx["gana"].format(nombre=("+" + miles(self.suma, self.tx["sep"])) if self.ganador == 0
                                         else "\u00d72")
            pegar(out, texto_rgba(txt, 96, g.base, borde=8), W / 2, (self.arenas[0].cy + self.arenas[1].cy) / 2,
                  centrado_v=True)
        pegar(out, self.img_usuario, W / 2, 1740)


class Bombas(Escena):
    """Bombas con vida dentro del círculo. Al explotar: +N bolas o x2 a todas."""
    C_SUMA = (90, 220, 255)
    C_MULT = (255, 90, 60)

    def __init__(self, *args):
        super().__init__(*args)
        a = Arena(CX, CY, R0, int(self.cap * 1.05) + 64, self.r_min, self.rng)
        a.nueva(CX + 40, CY - 60, 520, -200, self.color(0))
        self.arenas = [a]
        self.img_titulo = texto_rgba(self.tx["bombas"], 62, (255, 255, 255))
        patron = [("+", 1), ("+", 2), ("+", 3), ("+", 5), ("x", 2), ("+", 10), ("x", 2), ("+", 25), ("x", 2),
                  ("+", 50), ("x", 2), ("+", 100), ("x", 2), ("+", 250), ("x", 2), ("x", 2), ("+", 1000),
                  ("x", 2), ("x", 2), ("x", 2), ("x", 2)]
        self.ops, n = [], 1
        for op, v in patron:
            n2 = n + v if op == "+" else n * v
            if n2 > self.cap:
                break
            self.ops.append((op, v))
            n = n2
        self.vida_bomba = 2 * (self.t_fin - self.t0 - 1.5) / max(len(self.ops), 1)
        self.siguiente = 0
        self.activas = []
        self.proxima_t = self.t0
        self.ema = 1.0

    def _sitio(self, rad):
        for _ in range(60):
            rr = R0 * 0.55 * math.sqrt(self.rng.uniform(0.05, 1))
            an = self.rng.uniform(0, 2 * math.pi)
            x, y = CX + math.cos(an) * rr, CY + math.sin(an) * rr
            if all(math.hypot(x - b["x"], y - b["y"]) > (rad + b["rad"]) * 1.6 for b in self.activas):
                return x, y
        return CX, CY - R0 * 0.3

    def pre(self, t):
        a = self.arenas[0]
        if (not a.explotada and t >= self.proxima_t and len(self.activas) < 2
                and self.siguiente < len(self.ops) and t < self.t_fin - 1.0):
            op, v = self.ops[self.siguiente]
            self.siguiente += 1
            rad = 58.0 if op == "x" else 46.0
            x, y = self._sitio(rad)
            hp = max(2 if self.siguiente <= 3 else 3,
                     int(round(self.ema / max(len(self.activas) + 1, 1) * self.vida_bomba)))
            self.activas.append(dict(x=x, y=y, rad=rad, op=op, v=v, hp=hp, hp_max=hp, t=t,
                                     color=self.C_MULT if op == "x" else self.C_SUMA,
                                     etiqueta=("\u00d7%d" % v) if op == "x" else "+" + miles(v, self.tx["sep"])))
            self.proxima_t = t + 0.35
        a.nb = len(self.activas)
        for k, b in enumerate(self.activas):
            a.bx[k], a.by[k] = b["x"], b["y"]
            a.br[k] = b["rad"] * min(1.0, (t - b["t"]) / 0.3 + 0.05)   # aparece creciendo

    def logica(self, t):
        a = self.arenas[0]
        if a.explotada:
            return
        if t >= self.t_fin:
            self.activas = []
            self.explotar(a, t)
            return
        golpes_b = a.bg[:a.nb].copy()
        self.ema = 0.97 * self.ema + 0.03 * float(golpes_b.sum()) * FPS
        quedan = []
        for k, b in enumerate(self.activas):
            if golpes_b[k]:
                b["hp"] -= int(golpes_b[k])
                self.son.nota(t, (b["x"] - CX) / R0, 0.3)
            if b["hp"] > 0:
                quedan.append(b)
                continue
            self._explota(a, b, t)
        self.activas = quedan
        hits = a.golpes()
        if len(hits) and a.n < 30:
            self.son.nota(t, (a.x[hits[0]] - CX) / R0, 0.18)

    def _explota(self, a, b, t):
        fx = self.fx
        grande = b["op"] == "x"
        fx.chispas(b["x"], b["y"], 160 if grande else 90, b["color"], vel=(200, 1100 if grande else 800),
                   rad=(1.5, 4.0), vida=(0.5, 1.2))
        fx.onda(b["x"], b["y"], t, b["rad"] * (6 if grande else 4), b["color"], dur=0.55, grosor=12)
        fx.flash = max(fx.flash, 0.3 if grande else 0.1)
        fx.temblor = max(fx.temblor, 14 if grande else 6)
        fx.texto(texto_rgba(b["etiqueta"], 140 if grande else 110, b["color"], borde=6), b["x"], b["y"], t)
        a.empujon(b["x"], b["y"], b["rad"] * 5, 900)
        if grande:
            for _ in range(int(b["v"]) - 1):
                a.duplicar()
            self.son.rotura(t, (b["x"] - CX) / R0, 0.65)
        else:
            k = int(b["v"])
            rd = max(b["rad"], math.sqrt(k) * a.radio_para(a.n + k) * 1.4)
            cols = lambda m: np.array([self.color(a.n + i) for i in range(m)], np.uint8)
            a.rafaga(k, b["x"], b["y"], min(rd, R0 * 0.35), cols)
            self.son.pop(t, (b["x"] - CX) / R0)

    def dibujar(self, img, t):
        super().dibujar(img, t)
        a = self.arenas[0]
        for k, b in enumerate(self.activas):
            r = float(a.br[k])
            c = b["color"]
            disco(img, b["x"], b["y"], r, c[0] * 0.25, c[1] * 0.25, c[2] * 0.25, 0.95)
            anillo(img, b["x"], b["y"], r, 5.0, float(c[0]), float(c[1]), float(c[2]), 1.0, False, 0.0, 0.0)
            f = max(b["hp"], 0) / b["hp_max"]
            if f < 1:
                anillo(img, b["x"], b["y"], r + 10, 4.0, 255.0, 255.0, 255.0, 0.85, True,
                       -math.pi / 2, math.pi * (1 - f))
            else:
                anillo(img, b["x"], b["y"], r + 10, 4.0, 255.0, 255.0, 255.0, 0.85, False, 0.0, 0.0)

    def hud(self, out, t):
        super().hud(out, t)
        a = self.arenas[0]
        self.contador(out, a.n, self.color(a.n))
        for b in self.activas:
            if t - b["t"] > 0.25:
                pegar(out, texto_rgba(b["etiqueta"], 40, (255, 255, 255), max_ancho=int(b["rad"] * 1.9)),
                      b["x"], b["y"] - 8, centrado_v=True)
                pegar(out, texto_rgba(str(max(b["hp"], 0)), 24, b["color"]), b["x"], b["y"] + 24, centrado_v=True)


ESCENAS = {"multiplica": Multiplica, "batalla": Batalla, "escape": Escape, "rompe": Rompe,
           "suma_vs_mult": SumaVsMult, "bombas": Bombas}


# ============================================================================ render
def renderizar(cfg, salida):
    """cfg: modo, semilla, paleta, idioma, cap, suma, r_min, duracion, usuario."""
    rng = np.random.default_rng(cfg.get("semilla", 1))
    dur = float(cfg.get("duracion", 62))
    nfr = int(dur * FPS)
    son = Sonido(dur, rng)
    fx = Efectos(rng)
    esc = ESCENAS[cfg["modo"]](cfg, rng, son, fx)

    tmp = tempfile.mkdtemp(prefix="sim_")
    vid_tmp = os.path.join(tmp, "v.mp4")
    aud_tmp = os.path.join(tmp, "a.wav")
    ff = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "21", "-b:v", "0",
         "-maxrate", "25M", "-bufsize", "50M", "-g", "120", "-pix_fmt", "yuv420p", vid_tmp],
        stdin=subprocess.PIPE)

    canvas = np.zeros((H, W, 3), np.float32)
    for f in range(nfr):
        t = f / FPS
        esc.pre(t)
        for a in esc.arenas:
            a.paso()
        esc.logica(t)
        for a in esc.arenas:
            a.mantener_energia()
        fx.actualizar(1.0 / FPS)

        # estela: con pocas bolas se ve el rastro; con muchas, imagen limpia
        fade = 0.8 * float(np.clip(1 - math.log10(max(esc.n_total(), 1)) / 2.6, 0, 1))
        if fade > 0.01:
            canvas *= fade
        else:
            canvas[:] = 0
        for a in esc.arenas:
            pintar_bolas(canvas, a.x, a.y, a.cols, a.n, a.r)
        img = canvas.copy()
        esc.dibujar(img, t)
        fx.dibujar(img, t)
        out = img.astype(np.uint8)
        if fx.temblor > 0.8:
            d = int(fx.temblor)
            out = np.roll(out, (int(rng.integers(-d, d + 1)), int(rng.integers(-d, d + 1))), axis=(0, 1))
        if cfg.get("texto", False):        # por defecto: solo animación, sin textos
            esc.hud(out, t)
            fx.dibujar_textos(out, t)
        ff.stdin.write(out.tobytes())

    ff.stdin.close()
    ff.wait()
    son.guardar(aud_tmp)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", vid_tmp, "-i", aud_tmp,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
                    "-movflags", "+faststart", salida], check=True)
    os.remove(vid_tmp)
    os.remove(aud_tmp)
    os.rmdir(tmp)
    return {"bolas_finales": int(esc.n_total())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", default="multiplica", choices=list(ESCENAS))
    ap.add_argument("--paleta", default="arcoiris", choices=list(PALETAS))
    ap.add_argument("--idioma", default="en", choices=list(TEXTOS))
    ap.add_argument("--duracion", type=float, default=62, help="62 s: justo por encima del minuto que exige el programa de recompensas")
    ap.add_argument("--cap", type=int, default=20000, help="bolas máximas (en 'rompe': 2^roturas)")
    ap.add_argument("--suma", type=int, default=1000, help="bolas que da cada rotura en suma_vs_mult")
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--usuario", default="@tucanal")
    ap.add_argument("--salida", default="prueba.mp4")
    a = ap.parse_args()
    print(renderizar(vars(a), a.salida))
