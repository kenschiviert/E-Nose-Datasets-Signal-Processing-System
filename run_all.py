from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
GNUPLOT = Path(r"C:\Program Files\gnuplot\bin\gnuplot.exe")
PDFLATEX = Path(r"C:\Users\betha\AppData\Local\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe")
BIBTEX = Path(r"C:\Users\betha\AppData\Local\Programs\MiKTeX\miktex\bin\x64\bibtex.exe")


def run(command: list[str], cwd: Path = ROOT) -> None:
    print("$", " ".join(command))
    subprocess.run(command, cwd=cwd, check=True)


def generate_numbers() -> None:
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    rows = metrics["results"]
    best = max(rows, key=lambda row: row["mean_accuracy"])
    majority = rows[0]["majority_mean_accuracy"]
    values = {
        "Explosives": metrics["class_counts"]["Explosives"],
        "No_explosives": metrics["class_counts"]["No_explosives"],
        "best_accuracy": best["mean_accuracy"],
        "best_std": best["std_accuracy"],
        "best_T": best["T_seconds"],
        "best_feature": best["feature_type"],
        "best_model": best["model"],
        "best_compensation": "ya" if best["dynamic_compensation"] else "tidak",
        "majority": majority,
    }
    report_dir = ROOT / "report"
    report_dir.mkdir(exist_ok=True)
    lines = [
        "\\newcommand{\\NumExplosives}{%d}" % values["Explosives"],
        "\\newcommand{\\NumNoExplosives}{%d}" % values["No_explosives"],
        "\\newcommand{\\NumBestAccuracy}{%.2f\\%%}" % (100 * values["best_accuracy"]),
        "\\newcommand{\\NumBestStd}{%.2f\\%%}" % (100 * values["best_std"]),
        "\\newcommand{\\NumBestT}{%d}" % values["best_T"],
        "\\newcommand{\\NumBestFeature}{%s}" % values["best_feature"],
        "\\newcommand{\\NumBestModel}{%s}" % values["best_model"],
        "\\newcommand{\\NumBestCompensation}{%s}" % values["best_compensation"],
        "\\newcommand{\\NumMajorityAccuracy}{%.2f\\%%}" % (100 * values["majority"]),
    ]
    (report_dir / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    run([str(PYTHON), "scripts/export_unified.py"])
    run([str(PYTHON), "scripts/make_results.py"])
    generate_numbers()

    figures = ROOT / "results" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for script in sorted((ROOT / "gnuplot").glob("*.gp")):
        if script.name != "style.gp":
            run([str(GNUPLOT), str(script)])

    run([str(PYTHON), "-m", "pytest", "-q"])

    main_tex = ROOT / "report" / "main.tex"
    if main_tex.exists() and PDFLATEX.exists():
        run([str(PDFLATEX), "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=ROOT / "report")
        if BIBTEX.exists():
            run([str(BIBTEX), "main"], cwd=ROOT / "report")
        run([str(PDFLATEX), "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=ROOT / "report")
        run([str(PDFLATEX), "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=ROOT / "report")
    else:
        print("LaTeX tidak dijalankan: main.tex atau pdflatex tidak ditemukan")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
