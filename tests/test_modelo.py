import json, os
import numpy as np
import pytest
from PIL import Image

from modelo import EQUIPOS, CARPETA, cargar_todos

CAMPOS = ["nombre", "version", "equipo", "archivo", "salida", "entrada", "metricas_modelo_entregado",
          "fuentes_de_datos", "limitaciones", "uso_previsto"]


@pytest.fixture(scope="module")
def modelos():
    return cargar_todos()


@pytest.mark.parametrize("equipo", EQUIPOS)
def test_ficha_completa(equipo):
    ficha = json.load(open(os.path.join(CARPETA, f"ficha_{equipo}.json"), encoding="utf-8"))
    assert all(c in ficha for c in CAMPOS)
    assert os.path.exists(os.path.join(CARPETA, ficha["archivo"]))
    assert ficha["entrada"]["lado"] == 96


@pytest.mark.parametrize("equipo", EQUIPOS)
def test_prob_en_rango(modelos, equipo):
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (80, 120, 3), dtype=np.uint8))
    p = modelos[equipo].prob_sin(img)
    assert 0.0 <= p <= 1.0


def test_acepta_imagen_en_gris_y_con_alfa(modelos):
    assert 0 <= modelos["casco"].prob_sin(Image.new("L", (50, 50), 128)) <= 1
    assert 0 <= modelos["casco"].prob_sin(Image.new("RGBA", (50, 50), (10, 20, 30, 255))) <= 1


def test_equipo_desconocido():
    from modelo import Clasificador
    with pytest.raises(ValueError):
        Clasificador("sombrero")
