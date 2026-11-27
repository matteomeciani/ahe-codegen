"""Helpers shared by the plotting scripts."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "out"


def detect_usable_latex():
    """True if matplotlib can render text with LaTeX (latex + cm-super present).

    Set PLOT_NO_LATEX=1 to force plain matplotlib text rendering.
    """
    if os.environ.get("PLOT_NO_LATEX") or os.environ.get("ROOFLINE_NO_LATEX"):
        return False
    if shutil.which("latex") is None:
        return False
    with tempfile.TemporaryDirectory() as tmp:
        tex = os.path.join(tmp, "t.tex")
        with open(tex, "w") as f:
            f.write(r"\documentclass{article}"
                    r"\usepackage{type1ec}\usepackage[utf8]{inputenc}"
                    r"\begin{document}x\end{document}")
        try:
            r = subprocess.run(
                ["latex", "-interaction=nonstopmode", "--halt-on-error",
                 f"--output-directory={tmp}", tex],
                capture_output=True, timeout=15,
            )
            return r.returncode == 0
        except Exception:
            return False
