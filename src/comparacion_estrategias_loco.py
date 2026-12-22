# ============================================================
# COMPARACIÓN DE ESTRATEGIAS (E0, E1, E5, E2, E3) + LEAVE-ONE-CITY-OUT
# Requiere haber ejecutado antes la celda del modelo E3, que define:
#   d, features, TARGET, K_VEC, K_CV, nuevo_modelo(), vecinos()
# ============================================================
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error

CIUDADES_LISTA = ["Bogota", "Medellin", "Cali"]

def z_por_ciudad(M, ciudad):
    """Z-score de cada columna dentro de cada ciudad."""
    M = M.copy()
    for c in ciudad.unique():
        m = (ciudad == c).values
        M.loc[m] = (M.loc[m] - M.loc[m].mean()) / M.loc[m].std().replace(0, 1)
    return M

# ---------- Objetivo (crudo y estandarizado por ciudad) ----------
y_raw = d[TARGET].reset_index(drop=True)
mu = d.groupby("city")[TARGET].transform("mean").values
sd = d.groupby("city")[TARGET].transform("std").values
y_z = pd.Series((d[TARGET].values - mu) / sd)

# ---------- Matrices de predictores por estrategia ----------
X_raw  = d[features].reset_index(drop=True)
X_city = pd.concat([X_raw, pd.get_dummies(d["city"], dtype=float).reset_index(drop=True)], axis=1)
X_z    = z_por_ciudad(X_raw, d["city"].reset_index(drop=True))
X_e3   = z_por_ciudad(pd.concat([X_raw, vecinos(d).reset_index(drop=True)], axis=1),
                      d["city"].reset_index(drop=True))

# nombre -> (X, ¿usa objetivo estandarizado?)
ESTRATEGIAS = {
    "E1  3 ciudades, sin info de ciudad": (X_raw,  False),
    "E5  + indicador de ciudad":          (X_city, False),
    "E2  estandarizar por ciudad":        (X_z,    True),
    "E3  = E2 + vecindad":                (X_e3,   True),
}
grp   = d["grp"].reset_index(drop=True)
city  = d["city"].reset_index(drop=True)

# ---------- (A) CV espacial: cada manzana se predice sin haber visto su bloque ----------
def cv_espacial(X, usa_z):
    y_fit = y_z if usa_z else y_raw
    oof = np.zeros(len(X))
    for tr, te in GroupKFold(K_CV).split(X, y_fit, grp):
        oof[te] = nuevo_modelo().fit(X.iloc[tr], y_fit.iloc[tr]).predict(X.iloc[te])
    return np.clip(oof * sd + mu, 0, 1) if usa_z else np.clip(oof, 0, 1)

filas = []
for nombre, (X, usa_z) in ESTRATEGIAS.items():
    pred = cv_espacial(X, usa_z)
    for c in CIUDADES_LISTA:
        m = (city == c).values
        filas.append({"Estrategia": nombre, "Ciudad": c,
                      "R2": r2_score(y_raw[m], pred[m]),
                      "MAE": mean_absolute_error(y_raw[m], pred[m]),
                      "Spearman": spearmanr(y_raw[m], pred[m])[0]})
res_cv = pd.DataFrame(filas)
print("=== (A) CV espacial por bloques ===")
print(res_cv.pivot(index="Estrategia", columns="Ciudad", values=["R2", "MAE", "Spearman"]).round(3))

# ---------- (B) Leave-one-city-out: ciudad de prueba NUNCA vista en el entrenamiento ----------
def loco(X, usa_z, ciudad_test, ciudades_train):
    tr = city.isin(ciudades_train).values
    te = (city == ciudad_test).values
    y_fit = y_z if usa_z else y_raw
    p = nuevo_modelo().fit(X[tr], y_fit[tr]).predict(X[te])
    if usa_z:
        # R2 en escala z: NO depende de la media/desv. observadas de la ciudad de prueba
        r2_z = r2_score(y_z[te], p)
        # R2 en escala 0-1: SÍ las usa (solo es posible si se conoce el IVC observado de la ciudad)
        p01 = np.clip(p * sd[te] + mu[te], 0, 1)
    else:
        r2_z, p01 = np.nan, np.clip(p, 0, 1)
    return {"R2_escala_0_1": r2_score(y_raw[te], p01),
            "R2_escala_z": r2_z,
            "MAE": mean_absolute_error(y_raw[te], p01),
            "Spearman": spearmanr(y_raw[te], p01)[0]}

filas = []
for c in ["Medellin", "Cali"]:
    otras = [x for x in CIUDADES_LISTA if x != c]
    filas.append({"Estrategia": "E0  solo Bogotá", "Ciudad": c, **loco(X_raw, False, c, ["Bogota"])})
    filas.append({"Estrategia": "E2  estandarizar por ciudad", "Ciudad": c, **loco(X_z,  True, c, otras)})
    filas.append({"Estrategia": "E3  con vecindad",           "Ciudad": c, **loco(X_e3, True, c, otras)})
res_loco = pd.DataFrame(filas)
print("\n=== (B) Leave-one-city-out (ciudad nueva no vista) ===")
print(res_loco.round(3).to_string(index=False))
print("\nNota: R2_escala_0_1 de E2/E3 usa la media y desviación observadas de la ciudad de prueba; "
      "R2_escala_z y Spearman no dependen de ellas.")
