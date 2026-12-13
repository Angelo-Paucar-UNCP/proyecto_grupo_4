import io, os
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import api

DEMO = os.path.join(os.path.dirname(__file__), "..", "datos", "demo")


@pytest.fixture(scope="module")
def cli():
    with TestClient(api.app) as c:
        yield c


def png():
    b = io.BytesIO()
    Image.new("RGB", (60, 60), (120, 90, 60)).save(b, "PNG")
    b.seek(0)
    return b


def test_salud(cli):
    r = cli.get("/salud")
    assert r.status_code == 200 and r.json()["estado"] == "ok"


def test_predecir(cli):
    r = cli.post("/predecir/casco", files={"archivo": ("x.png", png(), "image/png")})
    assert r.status_code == 200
    j = r.json()
    assert 0 <= j["prob_sin"] <= 1 and j["semaforo"] in ("verde", "amarillo", "rojo")


def test_equipo_invalido(cli):
    assert cli.post("/predecir/sombrero", files={"archivo": ("x.png", png(), "image/png")}).status_code == 404


def test_imagen_invalida(cli):
    r = cli.post("/predecir/casco", files={"archivo": ("x.png", io.BytesIO(b"no soy imagen"), "image/png")})
    assert r.status_code == 400


def test_zona_inexistente(cli):
    assert cli.get("/zona/luna").status_code == 404


@pytest.mark.skipif(not os.path.isdir(DEMO), reason="falta datos/demo (ver demo_zonas.py)")
def test_zona_contrato(cli):
    j = cli.get("/zona/taller").json()
    assert j["simulada"] is True
    for e, v in j["equipos"].items():
        assert set(v) == {"prob_sin", "semaforo", "n"} and 0 <= v["prob_sin"] <= 1


def test_semaforo():
    assert api.semaforo(0.1) == "verde" and api.semaforo(0.5) == "amarillo" and api.semaforo(0.9) == "rojo"
