# Ball Physics Video Engine

<img src="docs/demo.gif" width="240" align="right" alt="Neon rings scene rendered by the engine">

A 2D physics engine that **simulates thousands of bouncing balls and renders them as vertical "satisfying" videos** (1080×1920, 60 fps) with sound generated from the collisions. Built to produce short-form videos automatically, from the simulation to the caption and the posting schedule.

**Highlights**

- **Physics** compiled with **Numba** (`@njit`): gravity, elastic collisions with the walls, ball-to-ball collisions that lose a little energy and slowly recover it, so a crowd of balls stays alive without exploding. Every new ball is born from a real collision.
- **Sound** synthesised from the simulation: each hit plays a soft marimba-like note over a chord progression (NumPy + SciPy filters).
- **Rendering** frame by frame with NumPy / Pillow / OpenCV, encoded with **FFmpeg**.
- **Automation**: batch generation with captions, hashtags and a CSV posting calendar.

## Modes and scenes

| `motor.py --modo` | Rule |
|---|---|
| `multiplica` | One ball; every wall hit creates another one until the circle bursts |
| `batalla` | Four colours; each hit creates a ball of its colour, the winner is announced |
| `escape` | Rotating inner ring with a gap; each ball that escapes spawns two in the centre |
| `rompe` | The wall has hit points; when it breaks, explosion and ×2 balls |
| `suma_vs_mult` | Two arenas: +1000 per break vs ×2 per break — linear vs exponential growth |
| `bombas` | Bombs with hit points that give +N balls or ×2 when they explode |

`neon.py` adds seven neon scenes without text, one per weekday: rotating **rings**, **ellipse** foci, kaleidoscopic **flower**, **crusher** (hammers and pistons), spiked **cage**, glowing **arcs** and ball-to-ball **collisions**.

## Usage

Requires Python 3 and **FFmpeg** on the `PATH`.

```bash
pip install -r requirements.txt
cd generador
python motor.py --modo rompe --duracion 20 --salida prueba.mp4   # one test video
python neon.py --escena flor --salida flor.mp4                   # one neon scene
python lote.py --cantidad 6                                     # batch + captions + calendar.csv
python semana.py --dias 7 --por-dia 3                           # a week of videos, one type per day
```

Videos are written to `renders/`.

---

**ES** · Motor de física 2D que simula miles de bolas y genera vídeos verticales «satisfying» (1080×1920, 60 fps) con sonido creado a partir de los choques. Física acelerada con Numba, render con NumPy/Pillow/OpenCV y FFmpeg, y scripts para generar lotes con descripción, hashtags y calendario de publicación.

## License

MIT — see [LICENSE](LICENSE).
