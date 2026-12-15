# PRD.md — Especificación del Producto

## 1. Visión General
Transformar datos satelitales en inteligencia operativa accionable para actores de la economía azul en el Mar Argentino, combinando rigor científico con una interfaz clara, usable sin conocimientos de SIG.

## 2. Contexto del Desafío (Innovatón Space + CONAE)
Según el flyer oficial: usar datos satelitales, IA, ciencia de datos, geoinformática y visualización digital para análisis del Mar Argentino, con foco en productividad marina, actividad pesquera, planificación operativa y gestión sostenible. Se busca combinar tecnología, criterio científico, diseño de interfaces y visión de impacto para **usuarios reales**.
- Estado: "Próximamente / Challenge Track". Fechas, formato, equipos, premios, criterios de evaluación y datasets oficiales: **[A CONFIRMAR]**.

## 3. Ejes y Alcance

| Eje | Alcance MVP | Fase 2 / Extensión |
| :--- | :--- | :--- |
| **Productividad marina** | Clorofila-a, TSM, anomalías térmicas, frentes oceánicos, índice compuesto | Climatología multianual, estacionalidad |
| **Planificación operativa** | Mapa de zonas de interés oceanográfico y alertas por anomalía | Pronóstico a corto plazo, optimización de rutas |
| **Gestión sostenible** | Cruce de zonas de interés con Áreas Marinas Protegidas (AMP) | Presión pesquera sobre AMP con datos de actividad (AIS / Global Fishing Watch) |

**Fuera del MVP:** rutas óptimas, pronósticos, ingesta de AIS. Requieren datos y validación que hoy no están confirmados.

## 4. Usuarios Objetivo
- **Gestores públicos y organismos científicos:** indicadores agregados, series temporales y alertas sobre la ZEE.
- **Planificadores operativos / sector pesquero:** mapas claros de condiciones oceanográficas y zonas de interés, con explicación de por qué se sugiere cada zona.

## 5. Requisitos Funcionales (MVP)
- **RF-01 Ingesta geoespacial:** cargar series temporales de TSM y clorofila-a recortadas al Mar Argentino (ver `DATA_SOURCES.md`). Modo `sample` sin credenciales.
- **RF-02 Indicadores oceanográficos:** anomalía térmica respecto de climatología, gradiente de TSM en °C/km (frentes) e índice compuesto de productividad.
- **RF-03 Modelo de IA aplicada:** detección de anomalías espacio-temporales (Isolation Forest) y puntaje de interés oceanográfico, con explicabilidad por variable (SHAP).
- **RF-04 Visualización digital:** dashboard con selector de fechas, capas (TSM, clorofila, frentes, puntaje, ZEE, AMP), series temporales por región y exportación de reporte resumido (CSV/HTML).
- **RF-05 (opcional) Actividad pesquera:** capa de esfuerzo pesquero si hay fuente de datos accesible. No bloquea el MVP.

## 6. Requisitos No Funcionales
- Reproducible de extremo a extremo (un comando, con datos de muestra).
- Carga del dashboard < 5 s por fecha seleccionada (lectura de Parquet particionado).
- Documentación de unidades, fuentes y limitaciones visible en la interfaz.

## 7. Criterios de Éxito del Prototipo
- Pipeline reproducible desde dato crudo hasta visualización.
- Explicabilidad: qué variables impulsan cada zona o alerta.
- Interfaz comprensible para un usuario no SIG (validar con al menos 1-2 personas reales).
- Limitaciones declaradas: el puntaje indica **interés oceanográfico**, no captura esperada.

## 8. Riesgos
| Riesgo | Mitigación |
| :--- | :--- |
| Bases oficiales cambian el alcance | Mantener el MVP modular; revisar al publicarse |
| Cobertura de nubes en clorofila/TSM | Compuestos temporales (diarios → 8 días), máscaras de QA |
| Sin datos de actividad pesquera | MVP basado en proxys oceanográficos; actividad como extensión |
| Credenciales/API no disponibles | Plan B con `data/sample/` |
