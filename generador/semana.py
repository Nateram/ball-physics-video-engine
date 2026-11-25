"""Genera los vídeos de la semana: cada día de la semana tiene su tipo de vídeo y cada vídeo es una
variación distinta de ese tipo. Se guardan en una carpeta por tipo.

  python semana.py                              # 7 días x 3 vídeos, empezando mañana
  python semana.py --inicio 2026-11-30 --dias 7 --por-dia 3
  python semana.py --tipo flor --por-dia 5 --dias 1   # solo variaciones de un tipo

Carpetas (en ../renders/):
  1-lunes-anillos     anillos que giran; la bola escapa y los rompe
  2-martes-elipse     cada vez que una bola pasa por un foco, se duplica
  3-miercoles-flor    flor simétrica; cada punto duplica la bola
  4-jueves-aplastador al aplastar una bola, revienta en dos de otro color
  5-viernes-jaula     cada bote levanta un pincho y parte la bola en dos
  6-sabado-arcos      tocar un tramo brillante de la pared duplica la bola
  7-domingo-choques   cada choque entre dos bolas las duplica

Cada vídeo lleva al lado su .txt con la descripción, y ../renders/calendario.csv dice cuándo publicar cada uno.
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
sys.path.insert(0, AQUI)
from neon import variantes  # noqa: E402

RENDERS = os.path.normpath(os.path.join(AQUI, "..", "renders"))

# lunes=0 ... domingo=6
SEMANA = [("1-lunes", "anillos"), ("2-martes", "elipse"), ("3-miercoles", "flor"), ("4-jueves", "aplastador"),
          ("5-viernes", "jaula"), ("6-sabado", "arcos"), ("7-domingo", "choques")]

DESCRIPCIONES = {
    "es": {
        "anillos": ["¿Cuántos anillos rompe? 👀", "Espera al último anillo 🔊", "Una bola contra todos los anillos 😮‍💨"],
        "elipse": ["Cada vez que pasa por el punto, se duplica 🤯", "1 bola. Cada punto = x2 🔊",
                   "Todas vuelven al mismo punto... 👀"],
        "flor": ["Cada punto duplica la bola 🌸", "Empieza con 1 bola... 🤯", "Mira la simetría hasta el final 🔊"],
        "aplastador": ["Cada vez que la aplasta, se duplica 😳", "Aplastar = x2 🔨🔊", "¿Cuántas bolas habrá al final? 👇"],
        "jaula": ["Cada bote cierra la jaula y duplica la bola 😮", "1 bola. Espera al final.",
                  "¿Cuántas caben en la jaula? 👇"],
        "arcos": ["Si toca la luz, se duplica ✨", "Cada arco brillante = x2 🔊", "¿Cuántas bolas habrá al final? 👇"],
        "choques": ["Cada vez que chocan, se duplican 💥", "2 bolas... y mira cómo acaba 🤯", "Choque = x2 🔊"],
        "tags": "#satisfying #satisfactorio #simulacion #fisica #asmr #oddlysatisfying #parati #fyp #neon",
    },
    "en": {
        "anillos": ["How many rings can it break? 👀", "Wait for the last ring 🔊", "One ball vs every ring 😮‍💨"],
        "elipse": ["Every time it passes the point, it doubles 🤯", "1 ball. Every point = x2 🔊",
                   "They all come back to the same point... 👀"],
        "flor": ["Every point doubles the ball 🌸", "It starts with 1 ball... 🤯", "Watch the symmetry till the end 🔊"],
        "aplastador": ["Every time it gets crushed, it doubles 😳", "Crush = x2 🔨🔊", "How many balls by the end? 👇"],
        "jaula": ["Every bounce closes the cage and doubles the ball 😮", "1 ball. Wait for the end.",
                  "How many fit in the cage? 👇"],
        "arcos": ["If it touches the light, it doubles ✨", "Every glowing arc = x2 🔊", "How many balls by the end? 👇"],
        "choques": ["Every time they collide, they double 💥", "2 balls... watch how it ends 🤯", "Collision = x2 🔊"],
        "tags": "#satisfying #oddlysatisfying #simulation #physics #asmr #fyp #foryou #neon",
    },
}


def carpeta(tipo):
    dia = dict((t, d) for d, t in SEMANA)[tipo]
    return os.path.join(RENDERS, f"{dia}-{tipo}")


def ascii_(s):
    return s.replace("ñ", "n").replace("á", "a").replace("é", "e").replace("í", "i").replace("ó", "o").replace("ú", "u")


def plan(args):
    rng = random.Random(args.semilla)
    inicio = dt.date.fromisoformat(args.inicio) if args.inicio else dt.date.today() + dt.timedelta(days=1)
    usados = {}
    trabajos = []
    for d in range(args.dias):
        dia = inicio + dt.timedelta(days=d)
        tipo = args.tipo or SEMANA[dia.weekday()][1]
        vs = variantes(tipo)
        for j in range(args.por_dia):
            k = usados.get(tipo, rng.randrange(len(vs)))     # variantes en rotación: nunca dos iguales seguidas
            usados[tipo] = k + 1
            var = vs[k % len(vs)]
            hora = args.horas[j % len(args.horas)]
            semilla = rng.randint(1000, 9999)
            nombre = f"{dia.isoformat()}_{hora.replace(':', '')}_{tipo}-{ascii_(var)}_s{semilla}"
            d_ = DESCRIPCIONES[args.idioma]
            texto = rng.choice(d_[tipo]) + "\n\n" + d_["tags"]
            if args.usuario:
                texto += " #" + args.usuario.lstrip("@")
            trabajos.append(dict(dia=dia.isoformat(), hora=hora, tipo=tipo, variante=var, semilla=semilla,
                                 nombre=nombre, carpeta=carpeta(tipo), descripcion=texto))
    return trabajos


def render(t):
    os.makedirs(t["carpeta"], exist_ok=True)
    salida = os.path.join(t["carpeta"], t["nombre"] + ".mp4")
    if not os.path.exists(salida):
        subprocess.run([sys.executable, os.path.join(AQUI, "neon.py"), "--escena", t["tipo"], "--variante",
                        t["variante"], "--semilla", str(t["semilla"]), "--salida", salida],
                       check=True, capture_output=True)
    with open(os.path.join(t["carpeta"], t["nombre"] + ".txt"), "w", encoding="utf-8") as f:
        f.write(t["descripcion"] + "\n")
    return f'{os.path.basename(t["carpeta"])}/{t["nombre"]}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inicio", help="AAAA-MM-DD del primer día (por defecto mañana)")
    ap.add_argument("--dias", type=int, default=7)
    ap.add_argument("--por-dia", type=int, default=3)
    ap.add_argument("--horas", nargs="+", default=["13:00", "18:00", "21:30"])
    ap.add_argument("--tipo", choices=[t for _, t in SEMANA], help="forzar un tipo (ignora el día de la semana)")
    ap.add_argument("--idioma", default="es", choices=["es", "en"])
    ap.add_argument("--usuario", default="", help="@ del canal, se añade como hashtag")
    ap.add_argument("--paralelo", type=int, default=5)
    ap.add_argument("--semilla", type=int, default=None)
    args = ap.parse_args()

    trabajos = plan(args)
    with ThreadPoolExecutor(args.paralelo) as ex:
        for nombre in ex.map(render, trabajos):
            print("listo:", nombre, flush=True)

    os.makedirs(RENDERS, exist_ok=True)
    ruta_cal = os.path.join(RENDERS, "calendario.csv")
    nuevo = not os.path.exists(ruta_cal)
    with open(ruta_cal, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        if nuevo:
            w.writerow(["fecha", "hora", "carpeta", "archivo", "descripcion", "publicado"])
        for t in trabajos:
            w.writerow([t["dia"], t["hora"], os.path.basename(t["carpeta"]), t["nombre"] + ".mp4",
                        t["descripcion"].replace("\n", " "), "no"])
    print(f"\n{len(trabajos)} vídeos en {RENDERS}\nCalendario: {ruta_cal}")


if __name__ == "__main__":
    main()
