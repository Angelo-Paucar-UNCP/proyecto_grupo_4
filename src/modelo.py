"""Carga los modelos con su ficha JSON y calcula la probabilidad de que falte el equipo."""
import json
import os
import torch
from PIL import Image

from red import modelo, a_tensor

EQUIPOS = ("casco", "chaleco", "guantes", "lentes", "botas")
CARPETA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modelos")


class Clasificador:
    def __init__(self, equipo: str, carpeta: str = CARPETA):
        if equipo not in EQUIPOS:
            raise ValueError(f"equipo desconocido: {equipo}")
        with open(os.path.join(carpeta, f"ficha_{equipo}.json"), encoding="utf-8") as f:
            self.ficha = json.load(f)
        self.equipo = equipo
        self.lado = int(self.ficha["entrada"]["lado"])
        self.red = modelo()
        self.red.load_state_dict(torch.load(os.path.join(carpeta, self.ficha["archivo"]), map_location="cpu"))
        self.red.eval()

    def prob_sin(self, img: Image.Image) -> float:
        with torch.no_grad():
            return float(torch.sigmoid(self.red(a_tensor(img, self.lado))).item())


def cargar_todos(carpeta: str = CARPETA) -> dict:
    return {e: Clasificador(e, carpeta) for e in EQUIPOS}
