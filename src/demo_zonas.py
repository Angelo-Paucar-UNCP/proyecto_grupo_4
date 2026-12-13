"""Genera zonas SIMULADAS de ejemplo a partir de recortes de la particion test.

Uso: python demo_zonas.py --datos RUTA_PREP --salida datos/demo
Cada zona tiene una fraccion distinta de recortes "sin" por equipo. No son personas reales de la mina.
"""
import argparse, csv, os, random, shutil

ZONAS = {  # fraccion de recortes "sin equipo" simulada
    "bocamina": {"casco": .1, "chaleco": .1, "guantes": .2, "lentes": .3, "botas": .2},
    "chancado": {"casco": .2, "chaleco": .6, "guantes": .3, "lentes": .8, "botas": .3},
    "taller":   {"casco": .1, "chaleco": .2, "guantes": .7, "lentes": .6, "botas": .2},
    "almacen":  {"casco": .5, "chaleco": .3, "guantes": .2, "lentes": .2, "botas": .7},
}
N = 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--semilla", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.semilla)
    filas = [r for r in csv.DictReader(open(os.path.join(a.datos, "manifiesto.csv"))) if r["particion"] == "test"]
    if os.path.isdir(a.salida):
        shutil.rmtree(a.salida)
    for zona, fr in ZONAS.items():
        for equipo, f in fr.items():
            sin = [r for r in filas if r["equipo"] == equipo and r["estado"] == "sin"]
            con = [r for r in filas if r["equipo"] == equipo and r["estado"] == "con"]
            rng.shuffle(sin); rng.shuffle(con)
            k = round(N * f)
            elegidos = sin[:k] + con[:N - k]
            d = os.path.join(a.salida, zona, equipo)
            os.makedirs(d, exist_ok=True)
            for i, r in enumerate(elegidos):
                shutil.copy(os.path.join(a.datos, "recortes", r["ruta"]), os.path.join(d, f"{i:02d}.jpg"))
    print("zonas simuladas en", a.salida)


if __name__ == "__main__":
    main()
