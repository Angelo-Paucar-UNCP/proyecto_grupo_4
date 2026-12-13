# Verificación de EPP en minería: red neuronal + realidad virtual

Proyecto Final de Tecnologías Emergentes (escenario 4, ruta B). Una red neuronal estima, para cada equipo de protección personal (EPP), la probabilidad de que **falte**, y una escena de realidad virtual muestra esa probabilidad por zona de una mina **simulada**.

> Es una demostración académica. No debe usarse para decisiones de seguridad reales.

## Qué hace

- **Cinco clasificadores** (casco, chaleco, guantes, lentes, botas). Cada uno recibe un **recorte** del equipo y devuelve `prob_sin` (de 0 a 1): la probabilidad de que el equipo esté ausente.
- **API (FastAPI)** que carga los modelos con su ficha JSON y entrega los resultados por zona.
- **Escena de VR** (A-Frame o Unity) que consume la API y pinta cada zona en verde, amarillo o rojo.
- **Prueba del cable:** si la API se apaga, la escena muestra "sin conexión" y **no inventa alertas**.

Las zonas (bocamina, chancado, taller, almacén) son **simuladas**: se arman con recortes de ejemplo, no con una cámara en vivo. No hay un detector que encuentre el equipo en una foto completa; el sistema trabaja con recortes.

## Estructura

```
proyecto_grupoXX/
  README.md
  requirements.txt
  src/        código: red.py, modelo.py, api.py, cliente.py, prep_datos.py, entrenar.py,
              prep_externo_lentes.py, demo_zonas.py
  notebooks/  3 notebooks ejecutados: datos, entrenamiento, evaluación y despliegue
  tests/      pruebas con pytest (21)
  datos/      NO se sube a git (ver datos/README.md)
  modelos/    cnn_<equipo>.pt y ficha_<equipo>.json
  docs/       informe técnico (máx. 10 páginas)
  evidencias/ capturas y registros de pruebas
  bitacora_ia.md
```

## Instalación

Requiere Python 3.10 o superior. Se recomienda un entorno virtual.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

En Linux/macOS usa `python3` donde abajo aparece `python`. Las rutas se escriben con `/` en ambos sistemas.

## Uso

**1. Generar las zonas simuladas** (necesita el conjunto preparado; ver "Datos"):

```bash
python src/demo_zonas.py --datos RUTA_PREPARADA --salida datos/demo
```

**2. Encender la API:**

```bash
uvicorn api:app --app-dir src --port 8000
```

Rutas principales:

| Ruta | Qué hace |
|---|---|
| `GET /salud` | comprueba que la API y los modelos están cargados |
| `GET /fichas` | devuelve la ficha JSON de cada modelo |
| `POST /predecir/{equipo}` | sube un recorte y devuelve `prob_sin` y semáforo |
| `GET /zonas` | lista las zonas simuladas |
| `GET /zona/{zona}` | devuelve el contrato que consume la escena (abajo) |

Ejemplo de respuesta de `/zona/taller`:

```json
{"zona": "taller", "simulada": true,
 "equipos": {"lentes": {"prob_sin": 0.477, "semaforo": "amarillo", "n": 12}}}
```

Semáforo: verde si `prob_sin` < 0,30; amarillo entre 0,30 y 0,60; rojo si es mayor a 0,60.

**3. Pruebas:**

```bash
python -m pytest -q tests
```

**4. Reentrenar** (opcional):

```bash
python src/prep_datos.py --css RUTA --gl RUTA --tc RUTA \
  --extra ns=RUTA --extra pr=RUTA --extra rb=RUTA --salida RUTA_PREPARADA
python src/entrenar.py --datos RUTA_PREPARADA --salida modelos_nuevos --lado 96 --semilla 1
```

## Notebooks

Están en `notebooks/` y **ya vienen ejecutados** (se pueden leer sin correr nada). Para volver a correrlos hace falta el conjunto preparado, que no está en el repositorio:

| Notebook | Contenido |
|---|---|
| `01_preparacion_datos.ipynb` | fuentes, balance de clases, control de fugas |
| `02_entrenamiento_cnn.ipynb` | líneas base vs. CNN, curvas, filtros |
| `03_evaluacion_despliegue.ipynb` | recall de "sin", ROC, umbral, prueba externa de lentes, ficha, TorchScript, API y prueba del cable |

```bash
pip install notebook seaborn
```

Antes de abrir Jupyter, indica dónde están los datos (opcional; por defecto busca en `datos/`):

- Windows (PowerShell): `$env:EPP_PREPARADO="C:\ruta\preparado"; $env:EPP_EXTERNO="C:\ruta\externo_lentes"`
- Linux / macOS: `export EPP_PREPARADO=/ruta/preparado EPP_EXTERNO=/ruta/externo_lentes`

Luego `jupyter notebook notebooks/`. El notebook 2 entrena 5 redes y tarda unos 15 minutos en CPU.

## Datos

Los datos **no están en el repositorio** (los recortes contienen rostros). `datos/README.md` lista las fuentes y cómo obtenerlas. La preparación (`prep_datos.py`):

- recorta cada equipo "con" y "sin" de datasets en formato YOLO;
- agrupa por fuente y por imágenes casi idénticas (hash perceptual) y limita a 5 recortes por grupo;
- divide por grupo o por escena para **evitar fugas** entre entrenamiento, validación y prueba (se verificó que ningún grupo ni fuente cruza particiones);
- equilibra "con" y "sin" en validación y prueba.

## Resultados

Modelo con entrada de 96 × 96, promedio de 3 semillas, sobre la partición de prueba. La métrica principal es el **recall de "sin"**: dar por correcto un equipo ausente es el error costoso.

| Equipo | Prueba (n) | Acierto | Recall de "sin" |
|---|---|---|---|
| Casco | 260 | 0,873 ± 0,006 | 0,826 ± 0,036 |
| Chaleco | 640 | 0,904 ± 0,005 | 0,912 ± 0,014 |
| Guantes | 1304 | 0,904 ± 0,036 | 0,810 ± 0,071 |
| Lentes | 542 | 0,679 ± 0,020 | 0,675 ± 0,088 |
| Botas | 86 | 0,717 ± 0,031 | 0,806 ± 0,159 |

Lentes en una prueba externa (110 recortes de datasets no usados al entrenar): acierto 0,785 ± 0,099. En ella el modelo detecta casi todos los "sin" (0,964) pero deja pasar muchos "con" (recall 0,606).

Como referencia simple se usó una regresión logística con color y tamaño del recorte; la red debe superarla. Cada ficha JSON incluye las métricas del modelo entregado.

## Limitaciones

- **Cambio de dominio:** se entrenó con fotos de obra y fábrica, y la mina es simulada.
- **Lentes** es el equipo menos fiable: confunde lentes claros con ausencia de lentes.
- **Botas** tiene pocos ejemplos de "sin" y una prueba de solo 86 recortes; el resultado es inestable.
- **Guantes:** poca variedad de guantes en "con".
- Algunas etiquetas de los datasets tienen ruido, y el conjunto incluye fotos de stock con marca de agua.
- No hay detector: el sistema clasifica recortes, no fotos completas.

## Privacidad y ética

- No se suben rostros ni fotos de personas al repositorio.
- La escena solo muestra porcentajes por zona, nunca imágenes.
- **Sesgo:** los datasets tienen poca variedad de personas, tonos de piel y tipos de equipo; el modelo puede fallar más con grupos poco representados.
- No se usaron imágenes generadas por IA para entrenar.

## Uso de IA

Ver `bitacora_ia.md`.

## Licencias de los datos

Varios datasets de Roboflow Universe usados están bajo CC BY 4.0 (testcasque, PPE Detection de PR Workspace, PPE de roseinwwhite, No_Safety_Goggles). Para Construction Site Safety y PPE Combined Model v8, revisar la licencia en su página de origen antes de entregar. Detalle en `datos/README.md`.
