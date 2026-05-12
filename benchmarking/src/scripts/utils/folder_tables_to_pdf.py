import pandas as pd
import subprocess
from pathlib import Path
import tempfile
import sys

def escape_latex(text):
    """Escape LaTeX special characters for table cells."""
    if isinstance(text, (float, int)):
        return text
    text = str(text)
    replacements = [
        ("\\", r"\textbackslash{}"),  # must be first
        ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
        ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
        ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"),
    ]
    for char, repl in replacements:
        text = text.replace(char, repl)
    return text

def convert_csv_to_pdf(csv_path: Path):
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"❌ Failed to read {csv_path.name}: {e}")
        return

    # Escape cell content only (not column headers)
    df = df.map(escape_latex)
    df = df.map(str)

    latex_table = df.to_latex(index=False, escape=True, column_format="l" * len(df.columns))

    latex_doc = r"""\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage{booktabs}
\usepackage[margin=1in]{geometry}
\usepackage{graphicx}
\begin{document}
\small
\resizebox{\textwidth}{!}{%
""" + latex_table + r"""
}
\end{document}
"""

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        tex_file = tmp_path / "table.tex"
        tex_file.write_text(latex_doc)

        try:
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", tex_file.name],
                cwd=tmp_path,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError:
            print(f"❌ Failed to compile: {csv_path.name}")
            return

        compiled_pdf = tmp_path / "table.pdf"
        pdf_output = csv_path.with_suffix(".pdf")
        compiled_pdf.replace(pdf_output)
        print(f"✅ Saved: {pdf_output.relative_to(Path.cwd())}")

def convert_all_csvs_in_folder(folder_path: Path):
    csv_files = list(folder_path.rglob("*.csv"))
    if not csv_files:
        print("No CSV files found.")
        return

    for csv_path in csv_files:
        convert_csv_to_pdf(csv_path)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python csv_folder_to_pdf.py /path/to/folder")
    else:
        folder = Path(sys.argv[1]).resolve()
        if not folder.is_dir():
            print(f"Error: Not a folder: {folder}")
        else:
            convert_all_csvs_in_folder(folder)
