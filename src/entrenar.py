"""Entrena una CNN pequena por equipo (con/sin) y la compara con la linea base.

Metrica principal: recall de "sin" (equipo faltante dado por correcto es el error costoso).
Uso: python entrenar.py --datos RUTA_PREP --salida RUTA_MODELOS
"""
import argparse, csv, json, os, time
import numpy as np
import torch, torch.nn as nn
from PIL import Image

LADO = 64  # se puede cambiar con --lado
SEMILLA = 42
EPOCAS = 12


def cargar_externo(ext, minlado=32, max_por_imagen=2, semilla=SEMILLA):
    """Prueba externa de lentes: balancea con/sin (mismo numero de cada una)."""
    import random
    filas = list(csv.DictReader(open(os.path.join(ext, "manifiesto.csv"))))
    rng = random.Random(semilla)
    por = {"con": [], "sin": []}
    vistos = {}
    rng.shuffle(filas)
    for r in filas:
        im = Image.open(os.path.join(ext, r["ruta"])).convert("RGB")
        if min(im.size) < minlado or vistos.get(r["imagen"], 0) >= max_por_imagen:
            continue
        vistos[r["imagen"]] = vistos.get(r["imagen"], 0) + 1
        por[r["estado"]].append(np.asarray(im.resize((LADO, LADO)), np.uint8))
    n = min(len(por["con"]), len(por["sin"]))
    X = np.stack(por["con"][:n] + por["sin"][:n])
    y = np.array([0] * n + [1] * n, np.float32)
    return X, y


def cargar(datos, equipo):
    filas = [r for r in csv.DictReader(open(os.path.join(datos, "manifiesto.csv"))) if r["equipo"] == equipo]
    X = np.stack([np.asarray(Image.open(os.path.join(datos, "recortes", r["ruta"])).convert("RGB").resize((LADO, LADO)), np.uint8) for r in filas])
    y = np.array([r["estado"] == "sin" for r in filas], np.float32)
    p = np.array([r["particion"] for r in filas])
    return X, y, p


def modelo():
    def bloque(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(bloque(3, 16), bloque(16, 32), bloque(32, 64), bloque(64, 64),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))


def tensor(X):
    return torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255


def aumentar(xb):
    if np.random.rand() < 0.5:
        xb = xb.flip(3)
    # brillo/contraste y, a veces, escala de grises (para no depender del color)
    xb = (xb - 0.5) * (0.7 + 0.6 * torch.rand(xb.size(0), 1, 1, 1)) + 0.5 + 0.2 * (torch.rand(xb.size(0), 1, 1, 1) - 0.5)
    g = torch.rand(xb.size(0)) < 0.3
    xb[g] = xb[g].mean(1, keepdim=True).expand(-1, 3, -1, -1)
    return xb.clamp(0, 1)


def predecir(m, X):
    m.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(m(tensor(X[i:i + 512]))).squeeze(1) for i in range(0, len(X), 512)]).numpy()


def metricas(prob, y, umbral=0.5):
    pr = prob >= umbral
    return {"n": int(len(y)), "acc": float((pr == y).mean()), "recall_sin": float(pr[y == 1].mean()), "recall_con": float((~pr)[y == 0].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--lado", type=int, default=64)
    ap.add_argument("--equipos", default="casco,chaleco,guantes,lentes,botas")
    ap.add_argument("--ext", default=None, help="carpeta de prueba externa de lentes")
    ap.add_argument("--epocas", type=int, default=EPOCAS)
    ap.add_argument("--semilla", type=int, default=SEMILLA)
    a = ap.parse_args()
    global LADO
    LADO = a.lado
    os.makedirs(a.salida, exist_ok=True)
    torch.manual_seed(a.semilla); np.random.seed(a.semilla); torch.set_num_threads(2)
    todo = {}
    for equipo in a.equipos.split(","):
        X, y, p = cargar(a.datos, equipo)
        tr, va, te = p == "train", p == "valid", p == "test"
        Xt, yt = tensor(X[tr]), torch.from_numpy(y[tr])
        m = modelo()
        opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3)
        peso = torch.tensor((yt == 0).sum() / max(1, (yt == 1).sum()))
        fn = nn.BCEWithLogitsLoss(pos_weight=peso)
        mejor, mejor_estado, t0 = -1, None, time.time()
        for ep in range(a.epocas):
            m.train()
            idx = torch.randperm(len(Xt))
            for i in range(0, len(idx), 64):
                b = idx[i:i + 64]
                opt.zero_grad(); fn(m(aumentar(Xt[b].clone())).squeeze(1), yt[b]).backward(); opt.step()
            mv = metricas(predecir(m, X[va]), y[va])
            puntaje = (mv["recall_sin"] + mv["recall_con"]) / 2
            if puntaje > mejor:
                mejor, mejor_estado = puntaje, {k: v.clone() for k, v in m.state_dict().items()}
        m.load_state_dict(mejor_estado)
        res = {"valid": metricas(predecir(m, X[va]), y[va]), "test": metricas(predecir(m, X[te]), y[te]),
               "n_train": int(tr.sum()), "segundos": round(time.time() - t0)}
        if a.ext and equipo == "lentes":
            Xe, ye = cargar_externo(a.ext)
            res["externo"] = metricas(predecir(m, Xe), ye)
        torch.save(m.state_dict(), os.path.join(a.salida, f"cnn_{equipo}.pt"))
        todo[equipo] = res
        print(equipo, json.dumps(res), flush=True)
    json.dump(todo, open(os.path.join(a.salida, "resultados.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
