# AGENTS.md — Reglas y Contexto para Agentes de IA

## 1. Descripción del Proyecto
**Nombre:** Inteligencia Satelital para la Economía Azul Argentina (Desafío Innovatón Space + CONAE)
**Objetivo:** Prototipo que integra datos satelitales, IA, ciencia de datos, geoinformática y visualización digital para analizar el Mar Argentino (productividad marina, planificación operativa y gestión sostenible; actividad pesquera como extensión opcional).
**Estado:** el desafío está "Próximamente". Las bases oficiales (datasets, criterios, fechas) **aún no se publicaron**. No inventar requisitos oficiales: todo lo no confirmado se marca `[A CONFIRMAR]`.

## 2. Documentos de Contexto (leer en este orden)
1. `PRD.md` — alcance, usuarios, MVP y qué queda fuera.
2. `ARCHITECTURE.md` — flujo de datos, esquemas y decisiones de diseño.
3. `DATA_SOURCES.md` — fuentes concretas, resolución, licencia y plan B sin credenciales.
4. `TASKS.md` — plan por fases con checklist. Marcar `[x]` al completar.

## 3. Stack Tecnológico
- **Lenguaje:** Python 3.11+
- **Geoespacial / datos:** `xarray`, `netCDF4` / `h5netcdf`, `rasterio`, `rioxarray`, `geopandas`, `shapely`, `pyproj`, `pandas`, `numpy`, `scipy`, `pyarrow` (Parquet)
- **Descarga:** `copernicusmarine` (toolbox oficial CMEMS), `earthaccess` (NASA Earthdata / OceanColor)
- **ML / IA:** `scikit-learn` (Isolation Forest, baseline), `lightgbm` (modelo sustituto explicable), `shap`, `joblib`
- **Visualización:** `streamlit`, `folium` / `leafmap`, `plotly`
- **Calidad:** `pytest`, `ruff`

## 4. Estructura del Repositorio
```text
economia-azul-conae/
├── AGENTS.md
├── PRD.md
├── ARCHITECTURE.md
├── DATA_SOURCES.md
├── TASKS.md
├── README.md               # Instalación, uso y casos de uso (para la presentación)
├── requirements.txt
├── .env.example            # Sin credenciales reales
├── .gitignore              # Ignora data/raw, data/processed, models/*.joblib, .env
├── data/
│   ├── sample/             # Muestra chica (versionable, < 5 MB) para tests y demo sin credenciales
│   ├── raw/                # Crudos (NetCDF, GeoTIFF, CSV) - NO versionar
│   ├── processed/          # Parquet de features y predicciones - NO versionar
│   └── external/           # GeoJSON de ZEE y AMP (livianos; versionar solo si la licencia lo permite)
├── models/                 # Artefactos .joblib y métricas (.json). No versionar binarios pesados
├── notebooks/              # EDA y validación científica (sin lógica de negocio)
├── src/
│   ├── config.py           # Lectura de .env, constantes (AOI, CRS, resolución de grilla)
│   ├── ingestion/
│   ├── preprocessing/
│   ├── features/
│   ├── models/
│   └── visualization/
├── app/
│   └── main.py             # Solo UI; consume artefactos en modo lectura
└── tests/
```

## 5. Comandos Clave
- Instalar: `pip install -r requirements.txt`
- Linter: `ruff check .`
- Tests: `pytest tests/`
- Pipeline con muestra (sin credenciales): `python -m src.pipeline --source sample`
- Dashboard: `streamlit run app/main.py`

## 6. Reglas Estrictas (Do's & Don'ts)

### CRS y geometría
- **Almacenamiento y visualización:** `EPSG:4326` (WGS84).
- **Áreas:** reproyectar a `EPSG:6933` (EASE-Grid 2.0 Global, cilíndrica de área equivalente). **No usar** `EPSG:5347` (POSGAR 2007 Faja 5): cubre una franja angosta alrededor de -60° y distorsiona el resto del Mar Argentino.
- **Distancias:** usar cálculo geodésico (`pyproj.Geod`), no distancias euclidianas en grados ni en 6933.
- **Gradientes en `°C/km`:** una grilla en grados no tiene celdas de tamaño constante. Calcular dx = R·cos(lat)·Δlon y dy = R·Δlat (R = 6371 km) o reproyectar antes. Nunca dividir por grados.

### Validación espacial
- El **polígono de la ZEE** (más plataforma continental extendida, `[A CONFIRMAR]` fuente oficial) es la referencia de validez.
- El Bounding Box de trabajo es solo un prefiltro rápido: `lon [-70.0, -45.0]`, `lat [-58.0, -34.0]`. Ajustar al confirmar el polígono oficial. Los valores viven en `.env` / `src/config.py`, no hardcodeados.
- Antes de entrenar o inferir, verificar que las celdas estén dentro del polígono; descartar tierra y fuera de ZEE según el caso.

### Datos
- No commitear `.nc`, `.tif`, `.tiff`, `.parquet` ni `.joblib` pesados. Solo `data/sample/` (liviano).
- Nunca commitear `.env` ni credenciales.
- Rangos físicos válidos (descartar o marcar como inválido fuera de rango): `sst_c` ∈ [-2, 35] °C; `chl_a` ∈ [0.01, 100] mg/m³.
- La clorofila-a es log-normal: trabajar en `log10(chl_a)` para estadísticas y modelos.

### Trazabilidad científica
- Documentar en docstrings: unidades físicas, fuente, resolución, umbrales de QA (flags, máscaras de nubes) y fecha de procesamiento.
- Ninguna métrica o afirmación del dashboard sin fuente de datos y período indicados.

### Honestidad del modelo
- **No inventar etiquetas.** Sin datos de captura o esfuerzo pesquero, no hay target real. El baseline es no supervisado (Isolation Forest) más un índice compuesto basado en reglas; ver `ARCHITECTURE.md` §4.
- Reportar siempre qué mide cada puntaje (interés oceanográfico, no "captura esperada").

### Código
- Lógica de negocio y pipelines en `src/`; `app/main.py` y notebooks solo orquestan o muestran.
- Funciones puras y testeables; tipado y docstrings.
- Sin credenciales reales en tests: usar `data/sample/`.
