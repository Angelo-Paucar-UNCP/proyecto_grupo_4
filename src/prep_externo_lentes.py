"""Arma una prueba externa de lentes con datasets que NO se usan para entrenar.

con: cajas de 'safety glass' (Safety Glasses) y 'with glasses' (autolabeling-glasses)
sin: region de los ojos tomada de cajas 'face' sin gafas (autolabeling-glasses)
Uso: python prep_externo_lentes.py --sg RUTA --ag RUTA --salida RUTA
"""
import argparse, csv, glob, os
from PIL import Image

PADDING = 0.08
LADO_MAX = 256
LADO_MIN = 24


def cajas(txt):
    out = []
    for l in open(txt):
        p = l.split()
        v = list(map(float, p[1:]))
        if len(v) == 4:
            cx, cy, w, h = v
            out.append((int(p[0]), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        elif len(v) >= 6:
            xs, ys = v[0::2], v[1::2]
            out.append((int(p[0]), min(xs), min(ys), max(xs), max(ys)))
    return out


def inter(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return max(0, x2 - x1) * max(0, y2 - y1)


def recorte(im, x1, y1, x2, y2):
    W, H = im.size
    px, py = (x2 - x1) * PADDING, (y2 - y1) * PADDING
    x1, y1, x2, y2 = max(0, x1 - px), max(0, y1 - py), min(1, x2 + px), min(1, y2 + py)
    r = im.crop((int(x1 * W), int(y1 * H), int(x2 * W), int(y2 * H)))
    if min(r.size) < LADO_MIN:
        return None
    e = LADO_MAX / max(r.size)
    return r.resize((max(1, int(r.width * e)), max(1, int(r.height * e)))) if e < 1 else r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sg", required=True)
    ap.add_argument("--ag", required=True)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    os.makedirs(a.salida, exist_ok=True)
    filas = []

    def guardar(r, estado, origen, base, k):
        ruta = f"{estado}/{origen}_{base[:40]}_{k}.jpg".replace(" ", "_")
        os.makedirs(os.path.join(a.salida, estado), exist_ok=True)
        r.convert("RGB").save(os.path.join(a.salida, ruta), quality=92)
        filas.append({"ruta": ruta, "estado": estado, "origen": origen, "imagen": base})

    for f in sorted(glob.glob(os.path.join(a.sg, "*", "images", "*.jpg"))):
        base = os.path.basename(f).rsplit(".", 1)[0]
        lab = f.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
        if not os.path.exists(lab):
            continue
        im = Image.open(f).convert("RGB")
        for k, (c, x1, y1, x2, y2) in enumerate(cajas(lab)):
            r = recorte(im, x1, y1, x2, y2)
            if r:
                guardar(r, "con", "sg", base, k)

    for f in sorted(glob.glob(os.path.join(a.ag, "*", "images", "*.jpg"))):
        base = os.path.basename(f).rsplit(".", 1)[0]
        lab = f.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
        if not os.path.exists(lab):
            continue
        im = Image.open(f).convert("RGB")
        cs = cajas(lab)
        gafas = [c[1:] for c in cs if c[0] == 9]
        for k, (c, x1, y1, x2, y2) in enumerate(cs):
            if c == 9:
                r = recorte(im, x1, y1, x2, y2)
                if r:
                    guardar(r, "con", "ag", base, k)
            elif c == 0:
                # region de los ojos dentro de la cara
                h, w = y2 - y1, x2 - x1
                ojos = (x1 + 0.05 * w, y1 + 0.22 * h, x2 - 0.05 * w, y1 + 0.55 * h)
                area = (ojos[2] - ojos[0]) * (ojos[3] - ojos[1])
                if any(inter(ojos, g) > 0.05 * area for g in gafas):
                    continue  # esa cara lleva gafas
                r = recorte(im, *ojos)
                if r:
                    guardar(r, "sin", "ag", base, k)

    with open(os.path.join(a.salida, "manifiesto.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["ruta", "estado", "origen", "imagen"])
        w.writeheader(); w.writerows(filas)
    print({e: sum(1 for r in filas if r["estado"] == e) for e in ("con", "sin")})


if __name__ == "__main__":
    main()
