"""Genera un lote de vídeos listos para publicar + descripciones + calendario (3 al día).

Ejemplos:
  python lote.py                         # 21 vídeos (1 semana a 3/día) empezando mañana
  python lote.py --cantidad 6 --inicio 2026-11-26
  python lote.py --idioma en --usuario @micanal --horas 13:00 18:00 21:30

Salida en ../renders/:
  2026-11-26_1300_multiplica_s4821.mp4   vídeo
  2026-11-26_1300_multiplica_s4821.txt   descripción + hashtags (copiar/pegar)
  calendario.csv                         fecha, hora, archivo, descripción
"""
import argparse
import csv
import datetime as dt
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

AQUI = os.path.dirname(os.path.abspath(__file__))
RENDERS = os.path.normpath(os.path.join(AQUI, "..", "renders"))
NEON = ["anillos", "giratorio", "foco", "flor", "jaula"]          # estilo de las referencias (neon.py)
MOTOR = ["suma_vs_mult", "multiplica", "bombas", "batalla", "rompe", "escape"]   # motor.py
MODOS = NEON + MOTOR
PALETAS = ["arcoiris", "fuego", "oceano", "neon", "oro", "hielo"]
CAPS = {"multiplica": [15000, 18000, 20000, 22000, 24000],
        "batalla": [12000, 14000, 16000, 18000],
        "escape": [7000, 8000, 9000, 10000],
        "rompe": [8192, 16384],                 # 2^roturas: 13 o 14 roturas
        "bombas": [15000, 20000],
        "suma_vs_mult": [500, 1000, 1000],  # aquí es la "suma" de cada rotura
        **{m: [0] for m in NEON}}

DESCRIPCIONES = {
    "es": {
        "multiplica": [
            "1 bola → {cap} bolas en {dur} segundos \U0001F92F Cada choque crea una bola nueva. Puntúa la satisfacción del 1 al 10 \U0001F447",
            "Empieza con UNA bola... y mira cómo acaba \U0001F633 ¿Aguantas hasta el final? \U0001F447",
            "Cada vez que la bola toca la pared, nace otra. Resultado: {cap} bolas \U0001F92F ¿Del 1 al 10?",
        ],
        "batalla": [
            "¿Qué color gana? \U0001F3C6 Elige el tuyo en los comentarios ANTES de que acabe \U0001F447",
            "Batalla de colores: cada choque crea una bola de su color \U0001F534\U0001F535\U0001F7E2\U0001F7E1 ¿Cuál es el tuyo?",
            "4 colores, 1 ganador. Comenta tu color antes del final \U0001F447",
        ],
        "escape": [
            "Cada bola que escapa crea 2 nuevas \U0001F501 ¿Cuántas habrá al final? \U0001F447",
            "El anillo gira y las bolas buscan la salida... cada escape = 2 bolas más \U0001F92F",
            "¿Cuántas bolas crees que escapan en {dur} segundos? Comenta tu número \U0001F447",
        ],
        "rompe": [
            "Cada vez que las bolas rompen la pared, se duplican 💥 ¿Hasta dónde llega? 👇",
            "Pared rota = x2 bolas. Empieza con 1... 😳 Puntúa del 1 al 10 👇",
            "1 → 2 → 4 → 8... así de rápido crece algo exponencial 🤯",
        ],
        "suma_vs_mult": [
            "+{cap} o x2: ¿cuál elegirías? 🤔 Mira hasta el final 👇",
            "Sumar {cap} parece mejor... hasta que no lo es 🤯 Así funciona el crecimiento exponencial",
            "Arriba +{cap}, abajo x2. Comenta cuál crees que gana ANTES del final 👇",
        ],
        "bombas": [
            "Cada bomba que explotan las bolas las multiplica 💣 ¿Cuántas habrá al final? 👇",
            "+1, +5, x2, +100, x2... 💥 Puntúa la satisfacción del 1 al 10 👇",
            "Las bolas rompen las bombas y las bombas crean más bolas 🤯",
        ],
        "anillos": ["¿Cuántos anillos rompe? 👀", "Espera al último anillo 🔊", "Una bola contra todos los anillos 😮‍💨"],
        "giratorio": ["Cada vez que la aplasta, se duplica 😳", "Aplastar = x2 🔨🔊", "¿Cuántas bolas habrá al final? 👇"],
        "foco": ["Cada vez que pasa por el punto, se duplica 🤯", "1 bola. Cada punto = x2 🔊", "Todas vuelven al mismo punto... 👀"],
        "flor": ["Cada punto duplica la bola 🌸", "Empieza con 1 bola... 🤯", "¿Cuántas bolas habrá al final? 👇"],
        "jaula": ["Cada bote encoge la bola y cierra la jaula 😮", "1 bola. Espera al final.", "¿Cuántos botes aguanta? 👇"],
        "tags": "#satisfying #satisfactorio #simulacion #fisica #asmr #oddlysatisfying #parati #fyp",
        "tags_modo": {"batalla": "#batalladecolores", "escape": "#escape", "multiplica": "#bolas",
                      "rompe": "#exponencial", "suma_vs_mult": "#exponencial", "bombas": "#explosion",
                      "anillos": "#neon", "giratorio": "#neon", "foco": "#neon", "flor": "#neon", "jaula": "#neon"},
    },
    "en": {
        "multiplica": [
            "1 ball → {cap} balls in {dur} seconds \U0001F92F Every bounce creates a new ball. Rate the satisfaction 1-10 \U0001F447",
            "It starts with ONE ball... watch how it ends \U0001F633 Can you make it to the end? \U0001F447",
            "Every time the ball hits the wall, a new one is born. Result: {cap} balls \U0001F92F 1-10?",
        ],
        "batalla": [
            "Which color wins? \U0001F3C6 Pick yours in the comments BEFORE the end \U0001F447",
            "Color battle: every bounce spawns a ball of the same color \U0001F534\U0001F535\U0001F7E2\U0001F7E1 Which one is yours?",
            "4 colors, 1 winner. Comment your color before the end \U0001F447",
        ],
        "escape": [
            "Every ball that escapes creates 2 new ones \U0001F501 How many by the end? \U0001F447",
            "The ring spins and the balls look for the exit... every escape = 2 more balls \U0001F92F",
            "How many balls escape in {dur} seconds? Comment your guess \U0001F447",
        ],
        "rompe": [
            "Every time the balls break the wall, they double 💥 How far does it go? 👇",
            "Broken wall = x2 balls. It starts with 1... 😳 Rate it 1-10 👇",
            "1 → 2 → 4 → 8... this is how fast exponential growth is 🤯",
        ],
        "suma_vs_mult": [
            "+{cap} or x2: which would you pick? 🤔 Watch till the end 👇",
            "Adding {cap} looks better... until it isn't 🤯 This is exponential growth",
            "Top +{cap}, bottom x2. Comment which one wins BEFORE the end 👇",
        ],
        "bombas": [
            "Every bomb the balls blow up multiplies them 💣 How many by the end? 👇",
            "+1, +5, x2, +100, x2... 💥 Rate the satisfaction 1-10 👇",
            "Balls break the bombs and the bombs make more balls 🤯",
        ],
        "anillos": ["How many rings can it break? 👀", "Wait for the last ring 🔊", "One ball vs every ring 😮‍💨"],
        "giratorio": ["Every time it gets crushed, it doubles 😳", "Crush = x2 🔨🔊", "How many balls by the end? 👇"],
        "foco": ["Every time it passes the point, it doubles 🤯", "1 ball. Every point = x2 🔊", "They all come back to the same point... 👀"],
        "flor": ["Every point doubles the ball 🌸", "It starts with 1 ball... 🤯", "How many balls by the end? 👇"],
        "jaula": ["Every bounce shrinks the ball and builds the cage 😮", "1 ball. Wait for the end.", "How many bounces can it take? 👇"],
        "tags": "#satisfying #oddlysatisfying #simulation #physics #asmr #fyp #foryou",
        "tags_modo": {"batalla": "#colorbattle", "escape": "#escape", "multiplica": "#balls",
                      "rompe": "#exponential", "suma_vs_mult": "#exponential", "bombas": "#explosion",
                      "anillos": "#neon", "giratorio": "#neon", "foco": "#neon", "flor": "#neon", "jaula": "#neon"},
    },
}


def miles(n, idioma):
    return f"{n:,}".replace(",", "." if idioma == "es" else ",")


def plan(args):
    rng = random.Random(args.semilla)
    inicio = dt.date.fromisoformat(args.inicio) if args.inicio else dt.date.today() + dt.timedelta(days=1)
    trabajos = []
    for i in range(args.cantidad):
        dia = inicio + dt.timedelta(days=i // len(args.horas))
        hora = args.horas[i % len(args.horas)]
        lista = NEON if args.modo == "neon" else MODOS
        modo = lista[i % len(lista)] if args.modo in ("neon", "todos") else args.modo
        semilla = rng.randint(1000, 9999)
        cap = rng.choice(CAPS[modo])
        paleta = rng.choice(PALETAS)
        nombre = f"{dia.isoformat()}_{hora.replace(':', '')}_{modo}_s{semilla}"
        d = DESCRIPCIONES[args.idioma]
        texto = rng.choice(d[modo]).format(cap=miles(cap, args.idioma), dur=int(args.duracion))
        texto += "\n\n" + d["tags"] + " " + d["tags_modo"][modo]
        if args.usuario != "@tucanal":
            texto += " #" + args.usuario.lstrip("@")
        trabajos.append(dict(dia=dia.isoformat(), hora=hora, modo=modo, semilla=semilla, cap=cap,
                             paleta=paleta, nombre=nombre, descripcion=texto))
    return trabajos


def render(t, args):
    salida = os.path.join(RENDERS, t["nombre"] + ".mp4")
    if os.path.exists(salida):
        return t["nombre"] + " (ya existía)"
    if t["modo"] in NEON:
        subprocess.run([sys.executable, os.path.join(AQUI, "neon.py"), "--escena", t["modo"],
                        "--semilla", str(t["semilla"]), "--salida", salida], check=True, capture_output=True)
        with open(os.path.join(RENDERS, t["nombre"] + ".txt"), "w", encoding="utf-8") as f:
            f.write(t["descripcion"] + "\n")
        return t["nombre"]
    cmd = [sys.executable, os.path.join(AQUI, "motor.py"), "--modo", t["modo"], "--paleta", t["paleta"],
           "--idioma", args.idioma, "--duracion", str(args.duracion), "--cap", str(t["cap"]),
           "--semilla", str(t["semilla"]), "--usuario", args.usuario, "--salida", salida]
    if t["modo"] == "suma_vs_mult":
        cmd += ["--suma", str(t["cap"])]
    subprocess.run(cmd, check=True, capture_output=True)
    with open(os.path.join(RENDERS, t["nombre"] + ".txt"), "w", encoding="utf-8") as f:
        f.write(t["descripcion"] + "\n")
    return t["nombre"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cantidad", type=int, default=21)
    ap.add_argument("--inicio", help="AAAA-MM-DD del primer vídeo (por defecto mañana)")
    ap.add_argument("--horas", nargs="+", default=["13:00", "18:00", "21:30"], help="horas de publicación cada día")
    ap.add_argument("--modo", default="neon", choices=["neon", "todos"] + MODOS,
                    help="neon = las 5 escenas de las referencias (por defecto); todos = también las de motor.py")
    ap.add_argument("--idioma", default="es", choices=["es", "en"])
    ap.add_argument("--usuario", default="@tucanal", help="nombre del canal que sale bajo el círculo")
    ap.add_argument("--duracion", type=float, default=62, help="segundos; 62 = justo más de 1 minuto (programa de recompensas)")
    ap.add_argument("--paralelo", type=int, default=4, help="vídeos renderizando a la vez")
    ap.add_argument("--semilla", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(RENDERS, exist_ok=True)
    trabajos = plan(args)
    with ThreadPoolExecutor(args.paralelo) as ex:
        for nombre in ex.map(lambda t: render(t, args), trabajos):
            print("listo:", nombre, flush=True)

    ruta_cal = os.path.join(RENDERS, "calendario.csv")
    nuevo = not os.path.exists(ruta_cal)
    with open(ruta_cal, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        if nuevo:
            w.writerow(["fecha", "hora", "archivo", "descripcion", "publicado"])
        for t in trabajos:
            w.writerow([t["dia"], t["hora"], t["nombre"] + ".mp4", t["descripcion"].replace("\n", " "), "no"])
    print(f"\n{len(trabajos)} vídeos en {RENDERS}\nCalendario: {ruta_cal}")


if __name__ == "__main__":
    main()
