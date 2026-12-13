"""Cliente que usa la escena de VR. Si la API no responde, NO inventa alertas ("prueba del cable")."""
import json
import urllib.error
import urllib.request


def consultar_zona(zona: str, url: str = "http://127.0.0.1:8000", timeout: float = 2.0) -> dict:
    try:
        with urllib.request.urlopen(f"{url}/zona/{zona}", timeout=timeout) as r:
            datos = json.loads(r.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError):
        return {"zona": zona, "estado": "sin_conexion", "alertas": []}
    alertas = [e for e, v in datos["equipos"].items() if v["semaforo"] == "rojo"]
    return {"zona": zona, "estado": "ok", "alertas": alertas, "equipos": datos["equipos"]}
