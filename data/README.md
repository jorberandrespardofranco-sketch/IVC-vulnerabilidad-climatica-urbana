# Datos

| Carpeta | Contenido | En Git |
|---|---|---|
| `raw/` | `Raw_data.csv`, datos crudos (≈104 MB) | No (supera 100 MB) |
| `processed/` | `ivc_df.csv`, base limpia usada para modelar (≈21 MB) | Sí |

## Fuentes
- Variables censales: DANE (Censo Nacional de Población y Vivienda 2018), nivel manzana.
- Variables satelitales: Dynamic World (cobertura del suelo, buffer de 100 m).
- Las variables que componen el IVC **no** forman parte de los 17 predictores del modelo.

> Verifica los términos de uso y licencia de los datos del DANE antes de redistribuirlos públicamente.

Los shapefiles/geodatabases usados para los mapas (manzanas, lote del predio, GDB de Cali)
se descargan desde su fuente oficial dentro del notebook y no se incluyen en el repositorio.
