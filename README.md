# Inteligencia Satelital para la Economía Azul Argentina

Prototipo para el desafío **Innovatón Space + CONAE**: transforma datos satelitales (temperatura superficial del mar y clorofila-a) en indicadores, alertas y mapas interactivos sobre el Mar Argentino, con IA explicable y una interfaz pensada para usuarios no especialistas en SIG.

> **Estado:** en desarrollo. Las bases oficiales del desafío aún no fueron publicadas; el alcance puede ajustarse (ver `PRD.md`).

## Qué hace
- Ingesta y limpieza de datos satelitales recortados al Mar Argentino.
- Cálculo de anomalías térmicas, frentes oceánicos (gradiente de TSM en °C/km) e índice compuesto de productividad.
- Detección de anomalías (Isolation Forest) y explicabilidad con SHAP.
- Dashboard interactivo: mapa por capas, series temporales, panel de alertas y exportación de reportes.

> El puntaje de productividad indica **interés oceanográfico**, no captura esperada.

## Usuarios objetivo
- Gestores públicos y organismos científicos.
- Planificadores operativos y sector pesquero.

## Instalación
```bash
git clone https://github.com/Euler81/economia-azul-conae..git
cd economia-azul-conae
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # completar credenciales solo si se usan datos remotos
```

## Uso
```bash
# Pipeline con datos de muestra (sin credenciales)
python -m src.pipeline --source sample

# Modelos: puntaje de productividad, anomalías y explicabilidad
python -m src.models.run --source sample

# Dashboard
streamlit run app/main.py

# Calidad
ruff check .
pytest tests/
```

## Dashboard (Fase 4)

Con los datos ya generados (ver **Uso**: `python -m src.pipeline --source sample` y
`python -m src.models.run --source sample`):

```bash
streamlit run app/main.py
```

Se abre en `http://localhost:8501`. Los mapas base se cargan desde internet.

| Pestaña | Qué muestra |
| :--- | :--- |
| Mapa | Una capa a la vez (temperatura, clorofila-a, gradiente térmico, puntaje o anomalía térmica) como imagen sobre el mapa, con la ZEE, las anomalías y un popup por clic. |
| Series temporales | Media y banda p10 a p90 por fecha de la variable elegida. |
| Alertas y explicación | Las anomalías más fuertes y la contribución exacta de cada componente al puntaje de una celda. |
| Modelo | Importancia de variables (SHAP y permutación) y distribución del puntaje. |
| Reporte | Descarga de un CSV y de un reporte HTML autocontenido. |
| Acerca de | Fuente, período, cobertura y limitaciones. |

La barra lateral permite elegir la fecha, la capa, la región (toda el área o una caja
geográfica) y si se muestran solo las celdas dentro de la ZEE.

Reglas que respeta la interfaz:

- Una celda sin puntaje es "sin evaluar": se dibuja en gris y se cuenta aparte. Nunca se
  cuenta como cero.
- Una capa sin datos (por ejemplo la anomalía térmica, que necesita una climatología) se
  explica en lugar de dibujarse vacía.
- Con datos sintéticos, el mapa, los gráficos y el reporte lo rotulan.
- La explicación por celda recalcula el puntaje con la misma normalización del índice y
  su suma reproduce el valor guardado.

Vista previa del mapa sin Streamlit (escribe `data/processed/preview_map.html`):

```bash
python -m src.visualization.preview --date 2024-03-15 --layer productivity_score
```

### Estructura de la capa de visualización

| Módulo | Responsabilidad |
| :--- | :--- |
| `src/visualization/data.py` | Lectura por fecha y columnas, filtros de región, resumen y series. |
| `src/visualization/maps.py` | Mapa de folium con capa raster, leyenda, ZEE, anomalías y popup. |
| `src/visualization/charts.py` | Gráficos de Plotly con unidades en español. |
| `src/visualization/explain_view.py` | Contribución exacta de cada componente al puntaje. |
| `src/visualization/report.py` | Reporte CSV y HTML. |
| `src/visualization/preview.py` | Vista previa del mapa sin Streamlit. |
| `src/visualization/dashboard.py` | Lógica del dashboard, sin dependencias de Streamlit. |
| `app/main.py` | Solo la interfaz de Streamlit. |

## Modelos (Fase 3)

`python -m src.models.run --source sample` lee `marine_grid` y genera:

- `data/processed/predictions/` (Parquet particionado por fecha):
  `productivity_score`, `anomaly_score` y `anomaly_flag`. Solo celdas con QA
  válido. Las celdas de borde sin gradiente quedan con puntaje nulo
  ("sin evaluar"), no en cero.
- `models/isolation_forest.joblib` (no versionado) y `models/metrics.json`
  (importancia de variables, pesos efectivos y notas de honestidad).

> **Advertencia:** el puntaje mide *interés oceanográfico* (clorofila y frentes
> térmicos), **no captura esperada**: el MVP no tiene datos de captura ni de
> esfuerzo pesquero. Con la muestra sintética los resultados solo validan la
> lógica del código y **no tienen valor científico**. LightGBM es un modelo
> sustituto para explicar el puntaje; su ajuste no es una validación.

## Datos de muestra (sintéticos)

`data/sample/` contiene un recorte **sintético** — TSM en °C, clorofila-a en mg/m³
y un polígono simplificado de ZEE — etiquetado como tal (`sample_is_synthetic=true`).
Sirve para correr `pytest`, el pipeline y el dashboard **sin credenciales**;
**no representa observaciones reales** ni tiene valor legal.

Regenerar o recrear la muestra:

```bash
python -m src.ingestion.make_sample
```

Los datos reales (CMEMS / NASA OceanColor) y el polígono oficial de la ZEE se
incorporan a `data/raw/` y `data/external/` cuando se confirmen fuentes y
acceso (ver `DATA_SOURCES.md`; la fuente oficial de la ZEE es `[A CONFIRMAR]`).

## Arquitectura (resumen)
`Ingesta → Preprocesamiento → Features → Modelos → Dashboard`

Detalle en [`ARCHITECTURE.md`](ARCHITECTURE.md). Fuentes de datos en [`DATA_SOURCES.md`](DATA_SOURCES.md).

## Documentación del proyecto
| Archivo | Contenido |
| :--- | :--- |
| `AGENTS.md` | Reglas y convenciones de desarrollo |
| `PRD.md` | Alcance, usuarios y requisitos |
| `ARCHITECTURE.md` | Pipeline, esquemas de datos y modelado |
| `DATA_SOURCES.md` | Fuentes, resolución y licencias |
| `TASKS.md` | Plan por fases |

## Casos de uso
1. **Gestor ambiental:** revisa anomalías térmicas recientes en la ZEE y su cercanía a Áreas Marinas Protegidas.
2. **Planificador operativo:** consulta zonas de interés oceanográfico (frentes y alta clorofila) con la explicación de por qué se sugieren.
3. **Científico:** explora series temporales por región y exporta resultados.

## Limitaciones
- Sin datos de captura o esfuerzo pesquero en el MVP: no se predice pesca, se identifican condiciones oceanográficas.
- Cobertura de nubes y clorofila costera con sesgo (ver `DATA_SOURCES.md`).

## Fuentes y créditos
Copernicus Marine, NASA OceanColor, GEBCO y CONAE (a confirmar). Ver licencias en `DATA_SOURCES.md`.

## Licencia
`[A DEFINIR]`
