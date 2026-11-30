"""Exécute les notebooks ReviewScope depuis la ligne de commande."""

import argparse
import json
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError


PROJECT_ROOT = Path(__file__).resolve().parent
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOKS = {
    0: "00_audit_nettoyage.ipynb",
    1: "01_coherence_texte_note.ipynb",
    2: "02_prediction_utilite.ipynb",
    3: "03_aspects_sentiment.ipynb",
    4: "04_non_supervise.ipynb",
    5: "05_enrichissement_croise.ipynb",
    6: "06_score_priorite.ipynb",
}


def display_cell_outputs(cell, cell_index, execute_reply=None):
    outputs = cell.get("outputs", [])
    if not outputs:
        return

    print(f"\n[Cellule {cell_index + 1}]")
    for output in outputs:
        output_type = output.get("output_type")
        if output_type == "stream":
            sys.stdout.write(output.get("text", ""))
            sys.stdout.flush()
        elif output_type in {"execute_result", "display_data"}:
            data = output.get("data", {})
            text = data.get("text/plain")
            if text:
                sys.stdout.write("".join(text) if isinstance(text, list) else text)
                sys.stdout.write("\n")
                sys.stdout.flush()
            else:
                formats = [name for name in data if name.startswith("image/")]
                if formats:
                    print(f"[Sortie graphique : {', '.join(formats)}]")
        elif output_type == "error":
            traceback = output.get("traceback", [])
            if traceback:
                print("\n".join(traceback), file=sys.stderr)


def run_notebook(module, sample_size=None):
    notebook_path = NOTEBOOKS_DIR / NOTEBOOKS[module]
    print(f"\n{'=' * 72}\nMODULE {module} — {notebook_path.name}\n{'=' * 72}", flush=True)

    notebook_data = json.loads(notebook_path.read_text(encoding="utf-8"))
    for cell_index, cell in enumerate(notebook_data["cells"]):
        cell.setdefault("id", f"cell-{cell_index}")
        if isinstance(cell.get("source"), list):
            cell["source"] = "".join(cell["source"])
    notebook = nbformat.from_dict(notebook_data)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None

    client_options = {
        "kernel_name": "python3",
        "timeout": None,
        "resources": {"metadata": {"path": str(NOTEBOOKS_DIR)}},
        "on_cell_executed": display_cell_outputs,
    }

    old_sample_size = os.environ.get("REVIEWSCOPE_SAMPLE_SIZE")
    if module == 2 and sample_size is not None:
        os.environ["REVIEWSCOPE_SAMPLE_SIZE"] = str(sample_size)

    try:
        NotebookClient(notebook, **client_options).execute()
    except CellExecutionError:
        print(f"\n[ERREUR] Échec du notebook du module {module}.", file=sys.stderr)
        raise
    finally:
        if module == 2 and sample_size is not None:
            if old_sample_size is None:
                os.environ.pop("REVIEWSCOPE_SAMPLE_SIZE", None)
            else:
                os.environ["REVIEWSCOPE_SAMPLE_SIZE"] = old_sample_size

    print(f"\n[OK] Module {module} terminé.", flush=True)


def run_modules(modules, sample_size=None):
    processed_data = PROJECT_ROOT / "data" / "processed" / "reviews_clean.csv"
    aspects_data = PROJECT_ROOT / "data" / "processed" / "aspects_sample.csv"

    for module in modules:
        if module != 0 and not processed_data.exists():
            print("Le fichier nettoyé est absent : exécution préalable du module 0.")
            run_notebook(0)

        if module == 4 and not aspects_data.exists():
            print("La matrice d'aspects est absente : exécution préalable du module 3.")
            run_notebook(3)

        run_notebook(module, sample_size=sample_size)


def positive_int(value):
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("doit être un entier") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("doit être supérieur à zéro")
    return number


def main():
    parser = argparse.ArgumentParser(
        description="Exécuter les notebooks ReviewScope et afficher leurs résultats dans le terminal."
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true", help="Exécuter les sept notebooks dans l'ordre")
    selection.add_argument(
        "--module",
        type=int,
        choices=sorted(NOTEBOOKS),
        help="Exécuter un notebook spécifique (module 0 à 6)",
    )
    parser.add_argument(
        "--sample",
        type=positive_int,
        help="Taille de l'échantillon du module 2 (par défaut : valeur du notebook)",
    )

    args = parser.parse_args()
    if args.all:
        modules = list(NOTEBOOKS)
    elif args.module is not None:
        modules = [args.module]
    else:
        parser.print_help()
        return 0

    try:
        run_modules(modules, sample_size=args.sample)
    except CellExecutionError:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
