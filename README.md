# Construcción del Índice de Vulnerabilidad Climática-Urbana integrando variables ambientales y socioeconómicas mediante Ciencia de Datos

Proyecto Aplicado para optar al título de **Magíster en Ciencia de Datos**
Pontificia Universidad Javeriana Cali — Facultad de Ingeniería y Ciencias, Maestría en Ciencia de Datos
Santiago de Cali, diciembre de 2026

**Autores:** Alexandra Ortiz Rodríguez · Andrés Felipe Ospina Nagles · Jorber Andrés Pardo Franco
**Directora:** Yady Tatiana Solano Correa

Este repositorio contiene el código, los resultados y la documentación del modelo de
aprendizaje automático (LightGBM) que estima el índice de vulnerabilidad (IVC) por manzana censal en **Bogotá**, y su
extensión a **Medellín** y **Cali**.

## Resumen del enfoque

- **Problema:** regresión supervisada del IVC normalizado (`ivc_n`, en [0, 1]) por manzana.
- **Predictores (17):** cobertura del suelo satelital (Dynamic World, buffer 100 m), estructura demográfica,
  características de la vivienda y uso del suelo (DANE). Sin coordenadas ni indicadores de ciudad.
  Ninguno de ellos es componente del IVC.
- **Validación espacial:** particiones y validación cruzada **agrupadas por bloque espacial**
  (`GroupShuffleSplit`, `GroupKFold`) para evitar fuga por autocorrelación.
- **Modelo:** LightGBM con hiperparámetros optimizados por búsqueda aleatoria (60 combinaciones, CV agrupada de 5 pliegues).
- **Extensión multiciudad (E3):** un modelo conjunto para Bogotá, Medellín y Cali con estandarización por ciudad (z-score)
  y variables de vecindad (promedio de los predictores en las 8 manzanas más cercanas).

## Resultados principales

**Bogotá — holdout de bloques no vistos (5.140 manzanas)**

| Modelo | R² | MAE | RMSE |
|---|---|---|---|
| Baseline (LightGBM por defecto) | 0,5507 | 0,0292 | 0,0380 |
| Ajustado | 0,5528 | 0,0291 | 0,0379 |

El ajuste de hiperparámetros mejoró poco la precisión y redujo el sobreajuste (brecha de R² entrenamiento–holdout de 0,124 a 0,099).

**Estrategia multiciudad E3 — predicción fuera de bloque (CV espacial, 5 pliegues)**

| Ciudad | R² | MAE | RMSE | Spearman |
|---|---|---|---|---|
| Bogotá | 0,682 | 0,023 | 0,031 | 0,825 |
| Medellín | 0,658 | 0,037 | 0,050 | 0,809 |
| Cali | 0,641 | 0,048 | 0,064 | 0,807 |

Comparación de estrategias (R² por ciudad: Bogotá / Medellín / Cali):
E1 sin información de ciudad −0,01 / 0,25 / 0,19 · E5 con indicador de ciudad 0,56 / 0,58 / 0,52 ·
E2 estandarizar por ciudad 0,56 / 0,57 / 0,51 · **E3 = E2 + vecindad 0,68 / 0,66 / 0,64**.

> Las cifras son de una sola corrida y deben leerse junto con las limitaciones descritas en el
> Capítulo 4 (`docs/capitulo4/`): estandarización con estadísticos de toda la ciudad,
> hiperparámetros ajustados solo con Bogotá y evaluación en ciudad no vista con una única repetición.

## Estructura del repositorio

```
ivc-vulnerabilidad-ml/
├── README.md
├── LICENSE · CITATION.cff · requirements.txt · .gitignore
├── data/
│   ├── raw/                 # Raw_data.csv (NO versionado, >100 MB)
│   └── processed/           # ivc_df.csv (base limpia)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_seleccion_modelo_pycaret.ipynb
│   └── 03_evaluacion_finetuning_lgbm.ipynb
├── src/
│   ├── satelital/           # código de extracción de variables satelitales
│   └── comparacion_estrategias_loco.py   # E1/E5/E2/E3 + leave-one-city-out
├── models/
│   └── modelo_ivc_multiciudad_E3.joblib
├── results/
│   ├── seleccion_modelo/    # ranking PyCaret (CV y holdout)
│   ├── evaluacion/          # métricas, tuning, splits, importancia, holdout
│   ├── figuras/
│   ├── mapas/               # mapas coropléticos Bogotá, Medellín, Cali
│   └── predicciones/        # predicciones por ciudad
├── docs/
│   ├── informes/            # capítulo EDA y reporte de selección de modelo (PDF)
│   └── capitulo4/           # Capítulo 4 (LaTeX + PDF)
└── tools/
    └── organizar_repo.py    # script que ordena la carpeta original del trabajo
```

## Cómo reproducir

1. Clona el repositorio y crea un entorno (Python 3.11 recomendado):
   ```bash
   git clone https://github.com/[USUARIO]/ivc-vulnerabilidad-ml.git
   cd ivc-vulnerabilidad-ml
   python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Coloca `Raw_data.csv` en `data/raw/` si quieres repetir la limpieza; para modelar basta `data/processed/ivc_df.csv`.
3. Ejecuta los notebooks en orden (`01` → `02` → `03`). Fueron desarrollados en **Google Colab**; las rutas `/content/...`
   deben ajustarse si los ejecutas en local. Los shapefiles de los mapas se descargan dentro del notebook 03.
4. Para la comparación de estrategias y el leave-one-city-out, ejecuta `src/comparacion_estrategias_loco.py`
   después de la celda del modelo E3 del notebook 03 (usa `d`, `features`, `vecinos()` y `nuevo_modelo()`).

## Notas

- Los notebooks se guardan **sin salidas** cuando pesan mucho, para mantener el repositorio liviano; los resultados
  numéricos y figuras están en `results/`.
- El modelo `.joblib` depende de las versiones de `scikit-learn` y `lightgbm` con que se entrenó.
- Capítulo 4 compilable con `docs/capitulo4/main.tex` (requiere `babel` en español).

## Licencia

Código bajo licencia MIT, © 2026 los autores (ver `LICENSE`). Los datos de origen (DANE, Dynamic World) están sujetos a sus propios términos de uso.
