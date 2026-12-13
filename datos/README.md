# Datos

Esta carpeta no se versiona (rostros). Fuentes usadas para entrenar y evaluar:

| Sigla | Dataset | Para qué | Licencia |
|---|---|---|---|
| css | Construction Site Safety | casco, chaleco | revisar en la fuente |
| gl | PPE Combined Model v8 (Roboflow), filtrado a guantes y lentes | guantes, lentes | revisar en la fuente |
| tc | PPE detection (testcasque, Roboflow) | los cinco equipos | CC BY 4.0 |
| pr | PPE Detection (PR Workspace, Roboflow) | lentes, botas, guantes, casco | CC BY 4.0 |
| rb | PPE (roseinwwhite, Roboflow) | botas, guantes, casco, chaleco | CC BY 4.0 |
| ns | No_Safety_Goggles (Astoria, Roboflow) | lentes ("sin") | CC BY 4.0 |

Prueba externa de lentes (no usada para entrenar): Safety Glasses (Roboflow, CC BY 4.0) y autolabeling-glasses (Roboflow, CC BY 4.0). Se armó con `src/prep_externo_lentes.py`.

Descartados: datasets con imágenes generadas por IA, por indicación del docente.

Para reproducir: descargar cada dataset en formato YOLOv8 desde su página y pasar las rutas a `src/prep_datos.py`.
