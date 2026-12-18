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
git clone <URL_DEL_REPO>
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
