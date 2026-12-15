# ARCHITECTURE.md — Arquitectura Técnica y Flujo de Datos

## 1. Flujo de Datos (Pipeline)
```text
[Fuentes] CMEMS (OSTIA TSM) / NASA OceanColor (clorofila) / CONAE [A CONFIRMAR] / ZEE y AMP / GEBCO
   ▼
[1. Ingesta  src/ingestion/]
   Descarga o lectura de NetCDF/GeoTIFF/GeoJSON -> data/raw/  (o data/sample/ en modo sample)
   ▼
[2. Preprocesamiento  src/preprocessing/]
   Recorte AOI -> QA/nubes/tierra -> rangos físicos -> reproyección a EPSG:4326 -> grilla común (GRID_RES_DEG)
   ▼
[3. Features  src/features/]
   sst_anomaly, thermal_gradient (°C/km geodésico), log_chl_a, batimetría, in_mpa, in_eez
   ▼  -> data/processed/marine_grid/  (Parquet particionado por date)
[4. Modelos  src/models/]
   Índice compuesto + Isolation Forest + modelo sustituto LightGBM + SHAP
   ▼  -> data/processed/predictions/  + models/*.joblib + models/metrics.json
[5. Presentación  app/main.py + src/visualization/]
   Mapa interactivo + series temporales + panel de alertas (solo lectura de artefactos)
```

## 2. Grilla común
- Resolución por defecto: `GRID_RES_DEG=0.05` (~5 km), configurable.
- `cell_id` (int32): índice único derivado de la grilla (`row * n_cols + col`), estable entre fechas. Permite joins y series por celda.
- Datos nativos de otra resolución se remuestrean a esta grilla (promedio para continuos; nearest para máscaras).

## 3. Esquemas de datos

### 3.1 `data/processed/marine_grid/` — features (partición `date=YYYY-MM-DD`)
| Columna | Tipo | Unidad / Formato | Descripción |
| :--- | :--- | :--- | :--- |
| `cell_id` | `int32` | — | Identificador estable de celda |
| `date` | `date32` | UTC | Fecha del compuesto (diario o N días) |
| `lat` | `float64` | grados (EPSG:4326) | Latitud del centroide |
| `lon` | `float64` | grados (EPSG:4326) | Longitud del centroide |
| `sst_c` | `float32` | °C | Temperatura superficial del mar |
| `sst_anomaly` | `float32` | °C | Desvío vs. climatología (ver §5) |
| `chl_a` | `float32` | mg/m³ | Clorofila-a |
| `log_chl_a` | `float32` | log10(mg/m³) | Transformación para modelado |
| `thermal_gradient` | `float32` | °C/km | Magnitud del gradiente de TSM (geodésico) |
| `depth_m` | `float32` | m (negativo bajo el nivel del mar) | Batimetría (GEBCO) |
| `in_eez` | `bool` | — | Celda dentro de la ZEE |
| `in_mpa` | `bool` | — | Celda dentro de un AMP |
| `qa_valid` | `bool` | — | Pasó QA y rangos físicos |

### 3.2 `data/processed/predictions/` — salidas del modelo (misma partición)
| Columna | Tipo | Unidad / Formato | Descripción |
| :--- | :--- | :--- | :--- |
| `cell_id` | `int32` | — | Clave para join con features |
| `date` | `date32` | UTC | Fecha |
| `productivity_score` | `float32` | [0, 1] | Índice de interés oceanográfico (no captura esperada) |
| `anomaly_score` | `float32` | continuo | Puntaje bruto de Isolation Forest |
| `anomaly_flag` | `int8` | 0/1 | Evento anómalo según umbral documentado |
| `model_version` | `string` | — | Versión del artefacto |

### 3.3 (Opcional) `data/processed/activity_grid/`
Esfuerzo pesquero agregado por `cell_id` y `date` (horas de actividad). Solo si hay fuente accesible (ver `DATA_SOURCES.md`). No requerido por el MVP.

## 4. Estrategia de modelado (sin target real)
No hay variable objetivo observada (captura/esfuerzo) en el MVP. Por eso:
1. **Índice compuesto determinista (`productivity_score`):** combina `log_chl_a` normalizado, `thermal_gradient` (frentes) y `sst_anomaly`, con pesos documentados y justificación científica. Es explicable por construcción.
2. **Detección de anomalías (`anomaly_flag`):** Isolation Forest no supervisado sobre las features. Umbral = percentil configurable, documentado.
3. **Modelo sustituto (opcional):** LightGBM que aproxima `productivity_score` desde las features, solo para obtener importancia y SHAP globales y locales. Se declara explícitamente como sustituto, no como predictor de captura.
4. **Fase 2:** si se incorpora esfuerzo pesquero (`activity_grid`), se puede entrenar un modelo supervisado con ese proxy y validación espacial/temporal (no aleatoria).

## 5. Climatología y anomalías
- `sst_anomaly = sst_c − climatología(día del año, celda)`.
- Climatología: de la serie histórica disponible (idealmente ≥ 10 años). Si el período es corto, indicar la limitación en la interfaz. Período base: **[A DEFINIR]**.

## 6. Decisiones de Diseño
- **Parquet particionado por fecha** (`pyarrow`) para lecturas rápidas desde el dashboard sin rasters pesados.
- **Desacople:** pipeline batch genera artefactos livianos; `app/main.py` los consume en solo lectura.
- **Config centralizada** en `src/config.py` (lee `.env`); sin constantes duplicadas.
- **Validación:** tests de CRS, rangos físicos, `cell_id` único por fecha, ausencia de NaN en columnas críticas, celdas dentro de AOI/ZEE.
