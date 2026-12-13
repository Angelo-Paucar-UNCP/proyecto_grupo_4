"""Preparacion de datos: recortes con/sin de 4 equipos de proteccion, sin fuga.

Une dos datasets de Roboflow en formato YOLO:
  - Construction Site Safety       -> casco y chaleco (con / sin)
  - PPE Combined Model (subconjunto) -> guantes y lentes (con / sin)

Pasos:
  1. Recortar cada caja y guardarla como JPEG (lado mayor <= 256 px).
  2. Agrupar recortes de la misma imagen fuente o casi iguales (hash
     perceptual, tambien contra su version volteada).
  3. Dividir por UNIDADES, nunca por recorte:
       - casco/chaleco: la unidad es el grupo de imagenes casi iguales.
       - guantes/lentes: la unidad es la ESCENA (familia de nombre de archivo),
         porque son fotogramas de pocas camaras repetidas.
  4. Dentro de cada particion, equilibrar con/sin de cada equipo.

  (tercera fuente: PPE detection de testcasque, con los cinco equipos)

Uso:
  python prep_datos.py --css RUTA --gl RUTA --tc RUTA [--extra pref=RUTA ...] --salida RUTA
"""

import argparse
import ast
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

SEMILLA = 42
LADO_MAX = 256
PADDING = 0.08
LADO_MIN = {"casco": 40, "chaleco": 48, "guantes": 32, "lentes": 24, "botas": 24}
RATIO_TRAIN = 3  # en train, "con" no supera 3 veces a "sin"
MAX_POR_GRUPO = 5
UMBRAL_HASH = 2
PARTES = ("train", "valid", "test")
PROPORCION = {"train": 0.70, "valid": 0.15, "test": 0.15}

NOMBRES_CSS = ["Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest",
               "Person", "Safety Cone", "Safety Vest", "machinery", "vehicle"]

# nombre de clase del dataset -> (equipo, estado)
EQUIPOS = {
    "Hardhat": ("casco", "con"),
    "NO-Hardhat": ("casco", "sin"),
    "Safety Vest": ("chaleco", "con"),
    "NO-Safety Vest": ("chaleco", "sin"),
    "Gloves": ("guantes", "con"),
    "NO-Gloves": ("guantes", "sin"),
    "Goggles": ("lentes", "con"),
    "NO-Goggles": ("lentes", "sin"),
    # dataset testcasque (nombres en minuscula)
    "helmet": ("casco", "con"),
    "no-helmet": ("casco", "sin"),
    "vest": ("chaleco", "con"),
    "no-vest": ("chaleco", "sin"),
    "gloves": ("guantes", "con"),
    "no-gloves": ("guantes", "sin"),
    "goggles": ("lentes", "con"),
    "no-goggles": ("lentes", "sin"),
    "boots": ("botas", "con"),
    "no-boots": ("botas", "sin"),
    # PPE Detection (PR Workspace)
    "Safety Helmet": ("casco", "con"),
    "No Safety Helmet": ("casco", "sin"),
    "Safety Glasses": ("lentes", "con"),
    "No Safety Glasses": ("lentes", "sin"),
    "No Gloves": ("guantes", "sin"),
    "Safety Shoes": ("botas", "con"),
    "No Safety Shoes": ("botas", "sin"),
    "No Safety Jacket": ("chaleco", "sin"),
    # PPE (roseinwwhite) y No_Safety_Goggles
    "hardhat": ("casco", "con"),
    "no_hardhat": ("casco", "sin"),
    "no_vest": ("chaleco", "sin"),
    "no_boots": ("botas", "sin"),
    "no_gloves": ("guantes", "sin"),
    "no_goggles": ("lentes", "sin"),
}


def raiz_fuente(nombre):
    """Nombre de la imagen original, sin el sufijo .rf.<hash> de Roboflow."""
    return re.split(r"\.rf\.", nombre)[0]


def familia(nombre):
    """Escena aproximada: nombre sin el numero final de fotograma."""
    n = raiz_fuente(nombre)
    n = re.sub(r"_(jpe?g|png)$", "", n, flags=re.I)
    n = re.sub(r"[-_ ]?\d+$", "", n)
    n = re.sub(r"\d+", "#", n)
    return n[:40]


def leer_nombres_yaml(ruta):
    with open(ruta) as f:
        m = re.search(r"names:\s*(\[.*\])", f.read())
    return ast.literal_eval(m.group(1))


def leer_cajas(ruta_txt):
    """Devuelve lista de (clase, cx, cy, w, h) normalizados."""
    cajas = []
    with open(ruta_txt) as f:
        for linea in f:
            p = linea.split()
            if len(p) < 5:
                continue
            c = int(float(p[0]))
            vals = [float(v) for v in p[1:]]
            if len(vals) == 4:
                cx, cy, w, h = vals
            else:
                xs, ys = vals[0::2], vals[1::2]
                cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                w, h = max(xs) - min(xs), max(ys) - min(ys)
            cajas.append((c, cx, cy, w, h))
    return cajas


def dhash(img):
    """Hash de diferencia de 64 bits (9x8 en gris)."""
    g = img.convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return np.uint64(v)


def recortar(img, caja):
    W, H = img.size
    _, cx, cy, w, h = caja
    x1, x2 = (cx - w / 2) * W, (cx + w / 2) * W
    y1, y2 = (cy - h / 2) * H, (cy + h / 2) * H
    px, py = (x2 - x1) * PADDING, (y2 - y1) * PADDING
    x1, y1 = max(0, x1 - px), max(0, y1 - py)
    x2, y2 = min(W, x2 + px), min(H, y2 + py)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    rec = img.crop((int(x1), int(y1), int(x2), int(y2)))
    esc = LADO_MAX / max(rec.size)
    if esc < 1:
        rec = rec.resize((max(1, int(rec.width * esc)), max(1, int(rec.height * esc))), Image.LANCZOS)
    return rec


def recolectar(raiz, nombres, prefijo, por_familia, dir_recortes):
    """Recorta todas las cajas utiles de un dataset. Devuelve registros."""
    registros = []
    for parte in PARTES:
        d_img = os.path.join(raiz, parte, "images")
        d_lab = os.path.join(raiz, parte, "labels")
        if not os.path.isdir(d_img):
            continue
        for nombre in sorted(os.listdir(d_img)):
            base = os.path.splitext(nombre)[0]
            txt = os.path.join(d_lab, base + ".txt")
            if not os.path.exists(txt):
                continue
            cajas = [c for c in leer_cajas(txt)
                     if c[0] < len(nombres) and nombres[c[0]] in EQUIPOS]
            if not cajas:
                continue
            img = Image.open(os.path.join(d_img, nombre)).convert("RGB")
            for k, caja in enumerate(cajas):
                equipo, estado = EQUIPOS[nombres[caja[0]]]
                rec = recortar(img, caja)
                if rec is None or min(rec.size) < LADO_MIN[equipo]:
                    continue
                clase = f"{equipo}_{estado}"
                rid = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{prefijo}_{parte}_{base[:40]}_{k}")
                ruta = os.path.join(clase, rid + ".jpg")
                os.makedirs(os.path.join(dir_recortes, clase), exist_ok=True)
                rec.save(os.path.join(dir_recortes, ruta), quality=90)
                registros.append({
                    "ruta": ruta, "clase": clase, "equipo": equipo, "estado": estado,
                    "origen": prefijo, "parte_original": parte, "imagen": nombre,
                    "fuente": prefijo + ":" + raiz_fuente(nombre),
                    "escena": prefijo + ":" + (familia(nombre) if por_familia else "global"),
                    "ancho": rec.width, "alto": rec.height,
                    "hash": dhash(rec),
                    "hash_volteado": dhash(rec.transpose(Image.FLIP_LEFT_RIGHT)),
                })
    return registros


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def hallar(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def unir(self, a, b):
        ra, rb = self.hallar(a), self.hallar(b)
        if ra != rb:
            self.p[rb] = ra


def agrupar(registros):
    """Grupos = misma fuente, o hash casi igual dentro de la misma escena."""
    n = len(registros)
    uf = UnionFind(n)
    por_fuente = {}
    for i, r in enumerate(registros):
        if r["fuente"] in por_fuente:
            uf.unir(por_fuente[r["fuente"]], i)
        else:
            por_fuente[r["fuente"]] = i
    ids_escena = {}
    esc = np.array([ids_escena.setdefault(r["escena"], len(ids_escena)) for r in registros])
    ids_ori = {}
    ori = np.array([ids_ori.setdefault(r["origen"], len(ids_ori)) for r in registros])
    h = np.array([r["hash"] for r in registros], dtype=np.uint64)
    hv = np.array([r["hash_volteado"] for r in registros], dtype=np.uint64)
    pares = 0
    paso = 400
    for ini in range(0, n, paso):
        bloque = h[ini:ini + paso, None]
        d = np.minimum(np.bitwise_count(bloque ^ h[None, :]),
                       np.bitwise_count(bloque ^ hv[None, :]))
        # duplicados dentro de la misma escena, o entre datasets distintos
        mismo = (esc[ini:ini + paso, None] == esc[None, :]) | (ori[ini:ini + paso, None] != ori[None, :])
        cerca = (d <= UMBRAL_HASH) & mismo
        for a, b in zip(*np.nonzero(cerca)):
            a = int(a) + ini
            b = int(b)
            if a < b:
                uf.unir(a, b)
                pares += 1
    grupos = defaultdict(list)
    for i in range(n):
        grupos[uf.hallar(i)].append(i)
    return list(grupos.values()), pares


def dividir(unidades, registros, rng):
    """Asigna cada unidad a una parte cuidando la proporcion por clase."""
    clases = sorted({r["clase"] for r in registros})
    total = Counter(r["clase"] for r in registros)
    meta = {p: {c: max(PROPORCION[p] * total[c], 1e-9) for c in clases} for p in PARTES}
    llevado = {p: Counter() for p in PARTES}
    unidades = list(unidades)
    rng.shuffle(unidades)
    unidades.sort(key=lambda u: -len(u))
    asignacion = {}
    for u in unidades:
        cu = Counter(registros[i]["clase"] for i in u)

        def falta(p):
            return sum(n * (meta[p][c] - llevado[p][c]) / meta[p][c] for c, n in cu.items())

        p = max(PARTES, key=falta)
        llevado[p].update(cu)
        for i in u:
            asignacion[i] = p
    return asignacion


def equilibrar(indices, registros, asign, rng):
    """valid y test: iguala con/sin de cada equipo. train: 'con' <= RATIO_TRAIN x 'sin'.

    Solo se descartan recortes de la clase mayoritaria, dentro de su propia particion.
    """
    conservar = set(indices)
    for p in PARTES:
        for equipo in LADO_MIN:
            con = [i for i in indices if asign[i] == p and registros[i]["equipo"] == equipo and registros[i]["estado"] == "con"]
            sin = [i for i in indices if asign[i] == p and registros[i]["equipo"] == equipo and registros[i]["estado"] == "sin"]
            rng.shuffle(con)
            rng.shuffle(sin)
            if p == "train":
                conservar.difference_update(con[RATIO_TRAIN * len(sin):])
                conservar.difference_update(sin[RATIO_TRAIN * len(con):])
            else:
                n = min(len(con), len(sin))
                conservar.difference_update(con[n:])
                conservar.difference_update(sin[n:])
    return sorted(conservar)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--css", required=True, help="Construction Site Safety (YOLO)")
    ap.add_argument("--gl", required=True, help="PPE Combined Model filtrado (YOLO)")
    ap.add_argument("--tc", required=True, help="PPE detection de testcasque (YOLO)")
    ap.add_argument("--extra", action="append", default=[],
                    help="fuente adicional PREFIJO=RUTA (YOLO), se puede repetir")
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()

    rng = random.Random(SEMILLA)
    dir_rec = os.path.join(a.salida, "recortes")
    os.makedirs(dir_rec, exist_ok=True)

    nombres_gl = leer_nombres_yaml(os.path.join(a.gl, "data.yaml"))
    nombres_tc = leer_nombres_yaml(os.path.join(a.tc, "data.yaml"))
    reg = recolectar(a.css, NOMBRES_CSS, "css", False, dir_rec)
    reg += recolectar(a.gl, nombres_gl, "gl", True, dir_rec)
    reg += recolectar(a.tc, nombres_tc, "tc", False, dir_rec)
    for e in a.extra:
        pref, ruta = e.split("=", 1)
        reg += recolectar(ruta, leer_nombres_yaml(os.path.join(ruta, "data.yaml")), pref, False, dir_rec)
    brutos = Counter(r["clase"] for r in reg)
    print("recortes brutos:", dict(brutos))

    grupos, pares = agrupar(reg)
    print("grupos:", len(grupos), "| pares casi iguales unidos:", pares)

    # tope por grupo para no sobrerrepresentar una fuente
    conservados = []
    for g in grupos:
        g = list(g)
        rng.shuffle(g)
        conservados.append(g[:MAX_POR_GRUPO])
    descartados_tope = len(reg) - sum(len(g) for g in conservados)
    print("descartados por tope de", MAX_POR_GRUPO, "por grupo:", descartados_tope)

    # unidades de particion: grupo (css) o escena completa (gl)
    unidades_css = [g for g in conservados if reg[g[0]]["origen"] != "gl"]
    por_escena = defaultdict(list)
    for g in conservados:
        if reg[g[0]]["origen"] == "gl":
            por_escena[reg[g[0]]["escena"]].extend(g)
    unidades = unidades_css + list(por_escena.values())
    asign = dividir(unidades, reg, rng)

    todos = [i for u in unidades for i in u]
    final = equilibrar(todos, reg, asign, rng)

    # ids de grupo y de unidad para el manifiesto
    gid = {i: k for k, g in enumerate(conservados) for i in g}
    uid = {}
    for k, u in enumerate(unidades):
        for i in u:
            uid[i] = k

    campos = ["ruta", "clase", "equipo", "estado", "origen", "imagen", "fuente",
              "escena", "grupo", "unidad", "particion", "ancho", "alto"]
    with open(os.path.join(a.salida, "manifiesto.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        for i in final:
            fila = {k: reg[i][k] for k in campos if k in reg[i]}
            fila["grupo"] = gid[i]
            fila["unidad"] = uid[i]
            fila["particion"] = asign[i]
            w.writerow(fila)

    usados = {reg[i]["ruta"] for i in final}
    for r in reg:
        if r["ruta"] not in usados:
            try:
                os.remove(os.path.join(dir_rec, r["ruta"]))
            except FileNotFoundError:
                pass

    resumen = {"semilla": SEMILLA, "brutos": dict(brutos), "grupos_total": len(grupos),
               "descartados_por_tope": descartados_tope, "final": {},
               "por_origen": dict(Counter(reg[i]["origen"] for i in final))}
    for p in PARTES:
        c = Counter(reg[i]["clase"] for i in final if asign[i] == p)
        resumen["final"][p] = dict(sorted(c.items()))
    with open(os.path.join(a.salida, "resumen.json"), "w") as f:
        json.dump(resumen, f, indent=2)
    print(json.dumps(resumen["final"], indent=2))


if __name__ == "__main__":
    main()
