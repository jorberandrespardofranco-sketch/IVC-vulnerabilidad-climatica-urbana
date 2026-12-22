#!/usr/bin/env python3
"""
Organiza la carpeta original "TRABAJO DE GRADO MAESTRIA IVC 2026" dentro de este repositorio.

Uso (desde la raíz del repositorio, con el RAR ya descomprimido):
    python tools/organizar_repo.py --origen "C:/ruta/TRABAJO DE GRADO MAESTRIA IVC 2026" --simular
    python tools/organizar_repo.py --origen "C:/ruta/TRABAJO DE GRADO MAESTRIA IVC 2026"

Opciones:
    --simular                 muestra qué haría, sin copiar nada
    --limpiar-salidas MODO    grandes (defecto, notebooks > 10 MB) | todos | ninguno
    --mover                   mueve en lugar de copiar

Copia (no borra nada de la carpeta original), renombra a nombres limpios y avisa
de archivos que GitHub rechaza (> 100 MB) o advierte (> 50 MB).
"""
import argparse, json, re, shutil, subprocess, sys, unicodedata
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
MB = 1024 * 1024


def limpio(nombre: str) -> str:
    """Quita ' (1)', acentos y espacios; minúsculas; conserva la extensión."""
    p = Path(nombre)
    base = re.sub(r"\s*\(\d+\)", "", p.stem)
    base = unicodedata.normalize("NFKD", base).encode("ascii", "ignore").decode()
    base = re.sub(r"[^A-Za-z0-9]+", "_", base).strip("_").lower()
    return f"{base}{p.suffix.lower()}"


def clasificar(rel: Path):
    """Devuelve la ruta destino (relativa a la raíz del repo) o None si no se reconoce."""
    partes = [x.lower() for x in rel.parts]
    nombre, suf = rel.name, rel.suffix.lower()
    ruta = "/".join(partes)

    if "clean data" in ruta and suf == ".csv":
        return Path("data/processed") / nombre
    if "raw data" in ruta and suf == ".csv":
        return Path("data/raw") / nombre
    if "codigo data satelital" in ruta:
        return Path("src/satelital") / nombre
    if "resultados eda" in ruta:
        return Path("docs/informes") / "capitulo_eda.pdf"
    if "resultados selecci" in ruta:
        if suf == ".csv":
            return Path("results/seleccion_modelo") / limpio(nombre)
        if suf == ".pdf":
            return Path("docs/informes") / "reporte_seleccion_modelo_pycaret.pdf"
    if suf == ".ipynb":
        if "1.eda" in ruta:
            return Path("notebooks/01_eda.ipynb")
        if "2.selecci" in ruta:
            return Path("notebooks/02_seleccion_modelo_pycaret.ipynb")
        if "3.evaluaci" in ruta:
            return Path("notebooks/03_evaluacion_finetuning_lgbm.ipynb")
    if "mapas coropleticos" in ruta and suf in (".png", ".jpg"):
        return Path("results/mapas") / limpio(nombre)
    if "3.evaluaci" in ruta:
        if suf == ".joblib":
            return Path("models/modelo_ivc_multiciudad_E3.joblib")
        if suf == ".png":
            return Path("results/figuras") / limpio(nombre)
        if suf == ".csv":
            return Path("results/evaluacion") / limpio(nombre)
    if "4.predicciones" in ruta and suf == ".csv":
        return Path("results/predicciones") / limpio(nombre)
    return None


def quitar_salidas(src: Path, dst: Path):
    nb = json.loads(src.read_text(encoding="utf-8"))
    for c in nb.get("cells", []):
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
    nb.get("metadata", {}).pop("widgets", None)
    dst.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


def intentar_extraer_rar(rar: Path, destino: Path) -> bool:
    for cmd in (["7z", "x", "-y", f"-o{destino}", str(rar)],
                ["unrar", "x", "-y", str(rar), str(destino) + "/"],
                ["bsdtar", "-xf", str(rar), "-C", str(destino)]):
        if shutil.which(cmd[0]):
            if subprocess.run(cmd, capture_output=True).returncode == 0:
                return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origen", required=True, type=Path)
    ap.add_argument("--simular", action="store_true")
    ap.add_argument("--mover", action="store_true")
    ap.add_argument("--limpiar-salidas", choices=["grandes", "todos", "ninguno"], default="grandes")
    a = ap.parse_args()

    if not a.origen.is_dir():
        sys.exit(f"No existe la carpeta de origen: {a.origen}")

    ok, omitidos, avisos, vistos = [], [], [], {}
    for f in sorted(p for p in a.origen.rglob("*") if p.is_file()):
        rel = f.relative_to(a.origen)
        destino = clasificar(rel)
        if destino is None:
            omitidos.append(rel)
            continue
        if destino in vistos:   # dos archivos al mismo destino: conserva el primero
            avisos.append(f"DUPLICADO: '{rel}' y '{vistos[destino]}' -> {destino}. Se conservó el primero.")
            continue
        vistos[destino] = rel
        tam = f.stat().st_size
        if tam > 100 * MB:
            avisos.append(f"{destino} pesa {tam/MB:.0f} MB: GitHub lo RECHAZA (>100 MB). Queda fuera de Git (.gitignore); compártelo por Releases/Zenodo/LFS.")
        elif tam > 50 * MB:
            avisos.append(f"{destino} pesa {tam/MB:.0f} MB: GitHub avisa por encima de 50 MB. Considera Git LFS.")
        limpiar = (destino.suffix == ".ipynb" and
                   (a.limpiar_salidas == "todos" or (a.limpiar_salidas == "grandes" and tam > 10 * MB)))
        ok.append((f, rel, destino, tam, limpiar))

    print(f"{'SIMULACIÓN' if a.simular else 'APLICANDO'}: {len(ok)} archivos reconocidos\n")
    for f, rel, destino, tam, limpiar in ok:
        marca = "  [sin salidas]" if limpiar else ""
        print(f"  {rel}\n    -> {destino}  ({tam/MB:.2f} MB){marca}")
        if a.simular:
            continue
        d = RAIZ / destino
        d.parent.mkdir(parents=True, exist_ok=True)
        if limpiar:
            quitar_salidas(f, d)
        elif a.mover:
            shutil.move(str(f), d)
        else:
            shutil.copy2(f, d)

    if not a.simular:   # RAR anidado de código satelital
        for r in (RAIZ / "src/satelital").glob("*.rar"):
            if intentar_extraer_rar(r, r.parent):
                print(f"\nExtraído: {r.name}")
            else:
                avisos.append(f"{r.relative_to(RAIZ)} es un RAR anidado: extráelo a mano en src/satelital/ y borra el .rar.")

    if omitidos:
        print("\nNo reconocidos (revísalos y bórralos o muévelos a mano):")
        for o in omitidos:
            print(f"  ? {o}")
    if avisos:
        print("\nAVISOS:")
        for x in avisos:
            print(f"  ! {x}")
    print("\nListo. Siguiente: git init && git add . && git commit -m 'Estructura inicial' (ver README).")


if __name__ == "__main__":
    main()
