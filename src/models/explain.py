"""Explicabilidad de modelos (Fase 3).

Referencias: ARCHITECTURE.md §4; AGENTS.md §6 (honestidad del modelo).

Entrena un **modelo sustituto LightGBM** que aproxima ``productivity_score``
desde las features oceánicas. Se declara explícitamente como sustituto para
explicar, **no** como predictor de captura. Un R² alto es esperable porque el
puntaje es una función determinista de las features: **no se reporta como
validación del modelo**.

Utiliza SHAP (TreeExplainer) sobre una muestra de hasta 5.000 celdas para
obtener importancia global y contribuciones locales por celda.

También calcula la importancia de variables del Isolation Forest por
permutación (cuánto cambia el ``anomaly_score`` al permutar cada variable).
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from src.models.score import FEATURE_COLUMNS

logger = logging.getLogger(__name__)

# Máximo de celdas para SHAP y permutación (rendimiento).
SHAP_MAX_CELLS: int = 5000


def _available_features(df: pd.DataFrame, features: tuple[str, ...]) -> list[str]:
    """Features con al menos un valor finito en celdas ``qa_valid``.

    Las que son todo NaN (por ejemplo ``sst_anomaly`` sin climatología) se
    excluyen de forma explícita.
    """
    qa_mask = df["qa_valid"].fillna(False).to_numpy(dtype=bool)
    avail: list[str] = []
    for f in features:
        if f in df.columns:
            vals = df.loc[qa_mask, f].to_numpy(dtype=float)
            if np.isfinite(vals).any():
                avail.append(f)
    return avail


def train_surrogate(
    df: pd.DataFrame,
    target: str = "productivity_score",
    features: tuple[str, ...] = FEATURE_COLUMNS,
    random_state: int = 42,
) -> lgb.LGBMRegressor:
    """Entrena LightGBM sustituto que aproxima ``productivity_score``.

    Solo usa celdas con ``qa_valid=True`` y sin NaN en target/features.
    Las features que son todo NaN se excluyen automáticamente. Las features
    realmente usadas quedan en el atributo ``trained_features_`` del modelo.
    """
    qa_mask = df["qa_valid"].fillna(False).to_numpy(dtype=bool)
    avail_features = _available_features(df, features)

    if not avail_features:
        raise ValueError("No hay features válidas para entrenar el sustituto.")

    mask = qa_mask & df[target].notna().to_numpy(dtype=bool)
    for f in avail_features:
        mask = mask & df[f].notna().to_numpy(dtype=bool)

    X = df.loc[mask, avail_features].to_numpy(dtype=float)
    y = df.loc[mask, target].to_numpy(dtype=float)

    if X.shape[0] == 0:
        raise ValueError("No hay celdas válidas para entrenar el sustituto.")

    model = lgb.LGBMRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.05,
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(X, y)
    model.trained_features_ = tuple(avail_features)
    logger.info(
        "Sustituto LightGBM entrenado: %d features, %d celdas.",
        len(avail_features),
        X.shape[0],
    )
    return model


def shap_global_importance(
    model: lgb.LGBMRegressor,
    df: pd.DataFrame,
    features: tuple[str, ...] = FEATURE_COLUMNS,
    max_cells: int = SHAP_MAX_CELLS,
    random_state: int = 42,
) -> pd.DataFrame:
    """Calcula importancia global SHAP (TreeExplainer) sobre muestra de celdas.

    Usa las mismas features con las que se entrenó el sustituto
    (``model.trained_features_``).
    """
    qa_mask = df["qa_valid"].fillna(False).to_numpy(dtype=bool)
    trained = getattr(model, "trained_features_", None)
    avail_features = list(trained) if trained else _available_features(df, features)

    if not avail_features:
        raise ValueError("No hay features válidas para SHAP.")

    X = df.loc[qa_mask, avail_features].to_numpy(dtype=float)
    if X.shape[0] == 0:
        raise ValueError("No hay celdas válidas para SHAP.")

    # Muestrear hasta max_cells para rendimiento.
    rng = np.random.default_rng(random_state)
    if X.shape[0] > max_cells:
        idx = rng.choice(X.shape[0], size=max_cells, replace=False)
        X_sample = X[idx]
    else:
        X_sample = X

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Importancia global = media absoluta de SHAP por feature.
    importance = pd.DataFrame(
        {
            "feature": avail_features,
            "shap_importance": np.abs(shap_values).mean(axis=0),
        }
    ).sort_values("shap_importance", ascending=False)

    logger.info("SHAP global calculado sobre %d celdas.", X_sample.shape[0])
    return importance.reset_index(drop=True)


def permutation_importance_if(
    score_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    feature_names: tuple[str, ...],
    n_repeats: int = 5,
    max_cells: int = SHAP_MAX_CELLS,
    random_state: int = 42,
) -> pd.DataFrame:
    """Importancia por permutación para el Isolation Forest.

    Método: para cada variable se permuta su columna (rompiendo su relación
    con las demás) y se mide el cambio medio absoluto del puntaje de anomalía
    respecto del puntaje original:

        importancia = media(|score(X_permutada) - score(X)|)

    Una variable que no influye en el puntaje da importancia 0. Se expresa en
    unidades del puntaje de anomalía y se promedia sobre ``n_repeats``
    permutaciones (``std`` = desvío entre repeticiones).

    Parámetros
    ----------
    score_fn : callable
        Función ``X -> puntajes`` (un valor por fila), por ejemplo el
        ``score_samples`` del Isolation Forest.
    X : np.ndarray
        Matriz (celdas x variables) sin NaN, con el mismo orden de columnas
        que ``feature_names``.
    """
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError(
            "Importancia por permutación: no hay celdas válidas (X vacío)."
        )
    if X.shape[1] != len(feature_names):
        raise ValueError("feature_names no coincide con las columnas de X.")

    rng = np.random.default_rng(random_state)
    if X.shape[0] > max_cells:
        X = X[rng.choice(X.shape[0], size=max_cells, replace=False)]

    base = np.asarray(score_fn(X), dtype=float)
    rows = []
    for i, name in enumerate(feature_names):
        deltas = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, i] = rng.permutation(Xp[:, i])
            perm = np.asarray(score_fn(Xp), dtype=float)
            deltas.append(float(np.mean(np.abs(perm - base))))
        rows.append(
            {
                "feature": name,
                "importance": float(np.mean(deltas)),
                "std": float(np.std(deltas)),
            }
        )
    logger.info("Importancia por permutación (IF) sobre %d celdas.", X.shape[0])
    return (
        pd.DataFrame(rows)
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def explain_cell_full(
    model: lgb.LGBMRegressor,
    explainer: shap.TreeExplainer,
    df: pd.DataFrame,
    cell_id: int,
    date: object,
    features: tuple[str, ...] = FEATURE_COLUMNS,
) -> dict | None:
    """Explica una celda: valor base, contribución SHAP por variable y predicción.

    Cumple ``base_value + sum(contributions) == prediction`` (aditividad SHAP,
    sobre el modelo sustituto). Usa las features con las que se entrenó el
    sustituto; las que son todo NaN (``sst_anomaly`` sin climatología) no
    participan. ``date`` acepta ``date``, ``Timestamp`` o texto ``YYYY-MM-DD``.

    Devuelve ``None`` si la celda/fecha no existe, no es ``qa_valid`` o tiene
    NaN en alguna de las features del sustituto (por ejemplo, celdas de borde
    sin gradiente).
    """
    trained = getattr(model, "trained_features_", None)
    feats = tuple(trained) if trained else tuple(features)

    wanted = pd.to_datetime(str(date)[:10])
    dates = pd.to_datetime(df["date"].astype(str).str[:10])
    mask = (
        (df["cell_id"] == cell_id)
        & (dates == wanted)
        & df["qa_valid"].fillna(False).astype(bool)
    )
    for f in feats:
        mask = mask & df[f].notna()

    rows = df.loc[mask]
    if rows.empty:
        return None

    X = rows.iloc[[0]][list(feats)].to_numpy(dtype=float)
    shap_values = np.asarray(explainer.shap_values(X))[0]
    base_value = float(np.ravel(explainer.expected_value)[0])

    return {
        "base_value": base_value,
        "contributions": {
            feat: float(val) for feat, val in zip(feats, shap_values, strict=True)
        },
        "prediction": float(model.predict(X)[0]),
    }


def explain_cell(
    model: lgb.LGBMRegressor,
    explainer: shap.TreeExplainer,
    df: pd.DataFrame,
    cell_id: int,
    date: object,
    features: tuple[str, ...] = FEATURE_COLUMNS,
) -> dict[str, float] | None:
    """Devuelve la contribución SHAP de cada variable para una celda dada.

    Retorna ``None`` si la celda/fecha no existe o tiene NaN en las features
    del sustituto. Ver :func:`explain_cell_full` para obtener también el valor
    base y la predicción.
    """
    result = explain_cell_full(model, explainer, df, cell_id, date, features)
    return None if result is None else result["contributions"]
