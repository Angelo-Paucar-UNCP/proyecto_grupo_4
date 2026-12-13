"""API que consume la escena de VR (u otro componente).

Ejecutar:  uvicorn api:app --app-dir src --port 8000
Los datos de zonas son SIMULADOS (recortes de ejemplo en datos/demo), no hay camara en vivo.
"""
import glob
import io
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from modelo import EQUIPOS, cargar_todos

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DEMO = os.environ.get("EPP_DEMO", os.path.join(RAIZ, "datos", "demo"))
ESTADO = {}


@asynccontextmanager
async def ciclo(app):
    ESTADO["modelos"] = cargar_todos()
    yield
    ESTADO.clear()


app = FastAPI(title="Verificacion de EPP (simulada)", version="1.0", lifespan=ciclo)


def semaforo(p: float) -> str:
    return "verde" if p < 0.30 else ("amarillo" if p <= 0.60 else "rojo")


@app.get("/salud")
def salud():
    return {"estado": "ok", "equipos": list(ESTADO["modelos"])}


@app.get("/fichas")
def fichas():
    return {e: m.ficha for e, m in ESTADO["modelos"].items()}


@app.post("/predecir/{equipo}")
async def predecir(equipo: str, archivo: UploadFile = File(...)):
    if equipo not in EQUIPOS:
        raise HTTPException(404, f"equipo desconocido: {equipo}")
    try:
        img = Image.open(io.BytesIO(await archivo.read()))
        img.load()
    except Exception:
        raise HTTPException(400, "la imagen no es valida")
    p = ESTADO["modelos"][equipo].prob_sin(img)
    return {"equipo": equipo, "prob_sin": round(p, 4), "semaforo": semaforo(p)}


@app.get("/zonas")
def zonas():
    return {"zonas": sorted(os.path.basename(d) for d in glob.glob(os.path.join(DEMO, "*")) if os.path.isdir(d)),
            "simulada": True}


@app.get("/zona/{zona}")
def zona(zona: str):
    base = os.path.join(DEMO, os.path.basename(zona))
    if not os.path.isdir(base):
        raise HTTPException(404, f"zona desconocida: {zona}")
    salida = {}
    for e in EQUIPOS:
        archivos = sorted(glob.glob(os.path.join(base, e, "*.jpg")))
        if not archivos:
            continue
        ps = [ESTADO["modelos"][e].prob_sin(Image.open(f)) for f in archivos]
        p = sum(ps) / len(ps)
        salida[e] = {"prob_sin": round(p, 3), "semaforo": semaforo(p), "n": len(ps)}
    return {"zona": zona, "simulada": True, "equipos": salida}
