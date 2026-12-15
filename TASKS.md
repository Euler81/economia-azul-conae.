# TASKS.md — Plan de Implementación Paso a Paso

> Marcar `[x]` al completar. Si las bases oficiales del desafío cambian el alcance, revisar `PRD.md` primero.

## Fase 0: Confirmaciones
- [ ] Revisar bases oficiales del desafío cuando se publiquen (fechas, formato, datasets, criterios).
- [ ] Confirmar fuentes y licencias de `DATA_SOURCES.md` (ZEE, AMP, CONAE, clorofila).
- [ ] Definir período base de climatología y fechas de trabajo.

## Fase 1: Configuración y Datos Base
- [ ] Crear entorno virtual, `requirements.txt`, `.gitignore`, `README.md` y estructura de carpetas (incl. `models/`, `data/sample/`, `src/config.py`).
- [ ] Descargar ZEE y AMP a `data/external/`.
- [ ] Implementar `src/config.py` (lectura de `.env`, AOI, CRS, `GRID_RES_DEG`).
- [ ] Implementar recorte AOI y validación contra polígono ZEE (`src/preprocessing/clip_aoi.py`).
- [ ] Incorporar muestra de TSM y clorofila-a en `data/sample/` (y descarga real en `data/raw/` si hay credenciales).

## Fase 2: Pipeline Geoespacial y Features
- [ ] Limpieza QA: máscaras de nubes/tierra, rangos físicos, grilla común y `cell_id` (`src/preprocessing/clean_grid.py`).
- [ ] Calcular `sst_anomaly`, `thermal_gradient` (°C/km geodésico), `log_chl_a`, `depth_m`, `in_eez`, `in_mpa` (`src/features/ocean_features.py`).
- [ ] Exportar `data/processed/marine_grid/` (Parquet particionado por `date`).
- [ ] Tests en `tests/test_preprocessing.py` y `tests/test_features.py`: CRS, rangos, `cell_id` único por fecha, NaN críticos, gradiente en km correcto (caso sintético conocido).

## Fase 3: Modelado e IA
- [ ] Índice compuesto `productivity_score` con pesos documentados (`src/models/score.py`).
- [ ] Baseline Isolation Forest y umbral de `anomaly_flag` (`src/models/train.py`).
- [ ] Modelo sustituto LightGBM y explicabilidad SHAP (`src/models/explain.py`).
- [ ] Exportar `data/processed/predictions/`, `models/*.joblib` y `models/metrics.json`.
- [ ] Validación: estabilidad temporal del score, revisión científica en 2–3 eventos conocidos (ej. frente del talud, floración), sin target falso.

## Fase 4: Visualización y Entregable
- [ ] Mapa interactivo con capas TSM, clorofila, frentes, puntaje, ZEE y AMP (`src/visualization/maps.py`).
- [ ] Dashboard en `app/main.py`: selector de fecha/región, series temporales, panel de alertas, exportación de reporte.
- [ ] Mostrar en la UI fuente, período, % de celdas válidas y limitaciones.
- [ ] Probar con 1–2 usuarios no técnicos y ajustar.
- [ ] Completar `README.md` (instalación, arquitectura, casos de uso, demo) para la presentación.

## Fase 5 (Extensión opcional)
- [ ] Integrar esfuerzo pesquero (Global Fishing Watch) y presión sobre AMP.
- [ ] Modelo supervisado con proxy de esfuerzo y validación espacio-temporal.
