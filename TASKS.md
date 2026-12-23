# TASKS.md — Plan de Implementación Paso a Paso

> Marcar `[x]` al completar. Si las bases oficiales del desafío cambian el alcance, revisar `PRD.md` primero.

## Fase 0: Confirmaciones
- [ ] Revisar bases oficiales del desafío cuando se publiquen (fechas, formato, datasets, criterios). *Verificado 2026-12-15 en innovaton.org: el programa "Innovatón Space" está activo pero las bases del desafío Economía Azul/CONAE aún no están publicadas.*
- [ ] Confirmar fuentes y licencias de `DATA_SOURCES.md` (ZEE, AMP, CONAE, clorofila).
- [ ] Definir período base de climatología y fechas de trabajo.

## Fase 1: Configuración y Datos Base
- [x] Crear entorno virtual, `requirements.txt`, `.gitignore`, `README.md` y estructura de carpetas (incl. `models/`, `data/sample/`, `src/config.py`).
- [ ] Descargar ZEE y AMP a `data/external/`. *Parcial: hay un polígono SINTÉTICO y simplificado en `data/sample/zee_simplified.geojson` (solo tests/demo). La fuente oficial (IGN/Cancillería/Marine Regions) sigue [A CONFIRMAR].* 
- [x] Implementar `src/config.py` (lectura de `.env`, AOI, CRS, `GRID_RES_DEG`).
- [x] Implementar recorte AOI y validación contra polígono ZEE (`src/preprocessing/clip_aoi.py`). *La interfaz admite `eez=None` mientras no haya polígono oficial.*
- [x] Incorporar muestra de TSM y clorofila-a en `data/sample/` (y descarga real en `data/raw/` si hay credenciales). *Se generó muestra SINTÉTICA etiquetada (`make_sample.py`); el recorte real queda pendiente de credenciales/fuentes.*

## Fase 2: Pipeline Geoespacial y Features
- [x] Limpieza QA: máscaras de nubes/tierra, rangos físicos, grilla común y `cell_id` (`src/preprocessing/clean_grid.py`). *Máscaras de tierra/nube se activan por nombre cuando las fuentes las provean [A CONFIRMAR].*
- [x] Calcular `sst_anomaly`, `thermal_gradient` (°C/km geodésico), `log_chl_a`, `depth_m`, `in_eez`, `in_mpa` (`src/features/ocean_features.py`). *depth_m e in_mpa nulos [A CONFIRMAR]; climatología/período base [A DEFINIR].*
- [x] Exportar `data/processed/marine_grid/` (Parquet particionado por `date`) (`src/export.py`).
- [x] Tests en `tests/test_preprocessing.py` y `tests/test_features.py`: CRS, rangos, `cell_id` único por fecha, NaN críticos, gradiente en km (caso sintético conocido), anomalía con climatología conocida, in_eez nulo/con polígono, esquema y lectura de partición.

## Fase 3: Modelado e IA
- [x] Índice compuesto `productivity_score` con pesos documentados (`src/models/score.py`).
- [x] Baseline Isolation Forest y umbral de `anomaly_flag` (`src/models/train.py`).
- [x] Modelo sustituto LightGBM y explicabilidad SHAP (`src/models/explain.py`).
- [x] Exportar `data/processed/predictions/`, `models/*.joblib` y `models/metrics.json`.
- [ ] Validación: estabilidad temporal del score, revisión científica en 2–3 eventos conocidos (ej. frente del talud, floración), sin target falso.

> Validación científica real (comparar el puntaje con eventos conocidos, como el frente del talud o floraciones) pendiente de datos reales [A CONFIRMAR]. Con la muestra sintética solo se verifica la lógica (ver `tests/test_models.py`).

## Fase 4: Visualización y Entregable
- [x] Mapa interactivo con capas TSM, clorofila, frentes, puntaje, ZEE y AMP (`src/visualization/maps.py`).
- [x] Dashboard en `app/main.py`: selector de fecha/región, series temporales, panel de alertas, exportación de reporte.
- [x] Mostrar en la UI fuente, período, % de celdas válidas y limitaciones.
- [ ] Probar con 1–2 usuarios no técnicos y ajustar.
- [x] Completar `README.md` (instalación, arquitectura, casos de uso, demo) para la presentación.
- [x] Parquet: se mantiene el esquema (todo el AOI) y el dashboard lee con filtros de partición y de columnas (`load_day`: ~0,24 s por fecha con 16.800 celdas). Reevaluar exportar solo las celdas observadas cuando haya datos reales.

## Fase 5 (Extensión opcional)
- [ ] Integrar esfuerzo pesquero (Global Fishing Watch) y presión sobre AMP.
- [ ] Modelo supervisado con proxy de esfuerzo y validación espacio-temporal.

> Estado Fase 4: la 4A (capa de datos, mapas, gráficos, explicación exacta del puntaje, reporte y vista previa en `src/visualization/`) y la 4B (dashboard de Streamlit en `app/main.py`, con su lógica en `src/visualization/dashboard.py`) están completas y probadas. Falta probar el dashboard con 1 o 2 personas no técnicas y ajustar.
