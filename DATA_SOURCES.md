# DATA_SOURCES.md — Fuentes de Datos

> Las bases oficiales del desafío aún no se publicaron. Esta lista es de trabajo. **Verificar producto exacto, resolución, licencia y acceso** antes de depender de cada fuente. Lo no confirmado queda como `[A CONFIRMAR]`.

| Variable | Fuente candidata | Acceso | Resolución / frecuencia (aprox.) | Notas |
| :--- | :--- | :--- | :--- | :--- |
| TSM | Copernicus Marine (CMEMS) – OSTIA L4 | `copernicusmarine` (login gratuito) | ~0.05°, diaria | Producto sin nubes (interpolado). `[A CONFIRMAR]` dataset ID |
| Clorofila-a | NASA OceanColor (MODIS-Aqua / VIIRS) o CMEMS Ocean Colour | `earthaccess` / descarga directa | ~4 km, diaria/8 días | Muchos huecos por nubes: usar compuestos |
| Datos CONAE (SAOCOM, SABIA-Mar, productos oceánicos) | GeoPortal / catálogo CONAE | `[A CONFIRMAR]` (puede no haber API con clave) | Según producto | SAOCOM es radar (SAR): útil para viento/derrames/embarcaciones, no clorofila |
| Batimetría | GEBCO | Descarga directa | ~450 m | Para frente del talud (~200 m) y filtros |
| ZEE Argentina | Fuente oficial (IGN / Cancillería) o Marine Regions | `[A CONFIRMAR]` | Vectorial | Validar versión y licencia |
| AMP | Protected Planet / Argentina.gob.ar (Parques Nacionales, Ley 27.490 y 27.757) | `[A CONFIRMAR]` | Vectorial | Verificar límites vigentes |
| Actividad pesquera (opcional) | Global Fishing Watch | API con token | Horas de esfuerzo por celda | Requiere registro, `[A CONFIRMAR]` términos |

## Plan B sin credenciales
- `data/sample/` contiene un recorte pequeño (pocas fechas y un subdominio del Mar Argentino) de TSM y clorofila, más ZEE/AMP simplificados.
- Permite correr `pytest`, el pipeline y el dashboard sin descargar nada.
- Si no hay muestra real aún, generar un dataset sintético **etiquetado como tal** (`sample_is_synthetic: true`) solo para tests, nunca para mostrar resultados científicos.

## Notas de calidad
- Clorofila cerca de la costa y en el Río de la Plata está dominada por sedimentos (aguas Caso 2): el algoritmo estándar sobrestima. Documentar o enmascarar.
- Cobertura de nubes alta en invierno austral en el sur: indicar % de celdas válidas por fecha en el dashboard.
