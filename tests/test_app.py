"""Tests de app/main.py con ``streamlit.testing.v1.AppTest`` (Fase 4B).

Corren el dashboard sin navegador sobre el almacén temporal del fixture
``dashboard_store``. No prueban cómo se ve el mapa (eso es de la revisión en el
navegador), sino que la app arma sus widgets, no falla y respeta las reglas.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.visualization.maps import LAYERS


def _script(grid_dir: str, pred_dir: str, metrics_path: str) -> None:
    from app.main import render

    render(grid_dir=grid_dir, pred_dir=pred_dir, metrics_path=metrics_path, eez_path=None)


def _app(store: dict, metrics_path: str | None = None) -> AppTest:
    args = (
        str(store["grid_dir"]),
        str(store["pred_dir"]),
        metrics_path or str(store["metrics_path"]),
    )
    return AppTest.from_function(_script, default_timeout=60, args=args)


def _metrics(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def test_app_renders_without_errors(dashboard_store) -> None:
    at = _app(dashboard_store).run()
    assert not at.exception
    assert "economía azul" in at.title[0].value
    assert any("DATOS SINTÉTICOS" in w.value for w in at.warning)
    assert [t.label for t in at.tabs] == [
        "Mapa",
        "Series temporales",
        "Alertas y explicación",
        "Modelo",
        "Reporte",
        "Acerca de",
    ]
    assert len(at.selectbox(key="day").options) == 2


def test_app_metrics_count_only_observed_cells_and_unscored(dashboard_store) -> None:
    at = _app(dashboard_store).run()
    values = _metrics(at)
    assert values["Celdas con observación"] == "10"
    assert values["Con puntaje"] == "9"
    assert values["Sin evaluar"] == "1"  # la celda de borde: no se cuenta como cero
    assert values["Anomalías"] == "2"


def test_app_layer_without_data_explains_instead_of_drawing(dashboard_store) -> None:
    at = _app(dashboard_store).run()
    index = list(LAYERS).index("sst_anomaly")
    at.selectbox(key="layer").select_index(index).run()
    assert not at.exception
    assert any("climatología" in info.value for info in at.info)


def test_app_only_eez_filters_cells(dashboard_store) -> None:
    at = _app(dashboard_store).run()
    assert at.checkbox(key="only_eez").disabled is False
    at.checkbox(key="only_eez").check().run()
    assert not at.exception
    assert _metrics(at)["Celdas con observación"] == "6"


def test_app_box_region_defaults_to_data_extent(dashboard_store) -> None:
    at = _app(dashboard_store).run()
    at.radio(key="region_mode").set_value("Caja geográfica").run()
    assert not at.exception
    assert _metrics(at)["Celdas con observación"] == "10"
    at.number_input(key="max_lat").set_value(-44.96).run()
    assert not at.exception
    assert _metrics(at)["Celdas con observación"] != "10"


def test_app_invalid_box_is_reported(dashboard_store) -> None:
    at = _app(dashboard_store).run()
    at.radio(key="region_mode").set_value("Caja geográfica").run()
    at.number_input(key="min_lon").set_value(10.0).run()
    assert not at.exception
    assert any("Caja inválida" in err.value for err in at.sidebar.error)


def test_app_other_date_runs(dashboard_store) -> None:
    at = _app(dashboard_store).run()
    at.selectbox(key="day").select_index(0).run()
    assert not at.exception


def test_app_explains_strongest_anomaly_by_default(dashboard_store) -> None:
    at = _app(dashboard_store).run()
    assert at.number_input(key="cell_id").value == 109
    assert any("reproduce el puntaje" in c.value for c in at.caption)


def test_app_unscored_cell_is_explained_as_such(dashboard_store) -> None:
    at = _app(dashboard_store).run()
    at.number_input(key="cell_id").set_value(100).run()
    assert not at.exception
    assert any("sin evaluar" in info.value for info in at.info)


def test_app_without_metrics_shows_hint_and_stops(dashboard_store, tmp_path: Path) -> None:
    at = _app(dashboard_store, metrics_path=str(tmp_path / "no_existe.json")).run()
    assert not at.exception
    assert any("models.run" in err.value for err in at.error)
    assert not at.tabs


def test_app_without_predictions_shows_hint_and_stops(dashboard_store, tmp_path: Path) -> None:
    store = {**dashboard_store, "pred_dir": tmp_path / "sin_predictions"}
    at = _app(store).run()
    assert not at.exception
    assert any("models.run" in err.value for err in at.error)
    assert not at.tabs


def test_app_entrypoint_runs_as_script() -> None:
    path = Path(__file__).resolve().parents[1] / "app" / "main.py"
    at = AppTest.from_file(str(path), default_timeout=60).run()
    assert not at.exception
    assert "economía azul" in at.title[0].value


def test_app_runs_without_repo_root_on_sys_path(tmp_path: Path) -> None:
    """Regresión: ``streamlit run app/main.py`` solo agrega ``app/`` al path.

    Se corre en un proceso aparte, sin PYTHONPATH y desde otra carpeta, porque
    dentro de pytest la raíz del repo ya está en el path (pytest.ini).
    """
    app_path = Path(__file__).resolve().parents[1] / "app" / "main.py"
    script = (
        "import sys\n"
        "from streamlit.testing.v1 import AppTest\n"
        f"at = AppTest.from_file({str(app_path)!r}, default_timeout=60).run()\n"
        "errors = [e.value for e in at.exception]\n"
        "print('EXC:', errors)\n"
        "print('TITLE:', [t.value for t in at.title])\n"
        "sys.exit(1 if errors else 0)\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "economía azul" in result.stdout
