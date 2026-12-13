"""Prueba del cable: con la API encendida la escena ve datos; apagada, no inventa alertas."""
import os, socket, threading, time
import pytest
import uvicorn

import api
from cliente import consultar_zona

DEMO = os.path.join(os.path.dirname(__file__), "..", "datos", "demo")


def puerto_libre():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def test_sin_api_no_hay_alertas():
    r = consultar_zona("taller", url=f"http://127.0.0.1:{puerto_libre()}", timeout=0.5)
    assert r["estado"] == "sin_conexion" and r["alertas"] == []


@pytest.mark.skipif(not os.path.isdir(DEMO), reason="falta datos/demo")
def test_encender_apagar_encender():
    p = puerto_libre()
    url = f"http://127.0.0.1:{p}"

    def arrancar():
        srv = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=p, log_level="error"))
        t = threading.Thread(target=srv.run, daemon=True); t.start()
        for _ in range(100):
            if srv.started:
                break
            time.sleep(0.1)
        return srv, t

    srv, t = arrancar()
    ok = consultar_zona("chancado", url=url)
    assert ok["estado"] == "ok" and "equipos" in ok
    srv.should_exit = True; t.join(10)                      # se desconecta el cable
    off = consultar_zona("chancado", url=url, timeout=0.5)
    assert off["estado"] == "sin_conexion" and off["alertas"] == []
