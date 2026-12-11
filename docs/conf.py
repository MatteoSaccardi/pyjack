"""Sphinx configuration for the local pyjack checkout."""

import os
from pathlib import Path
import sys
from importlib.metadata import PackageNotFoundError, version as distribution_version

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MPLBACKEND", "Agg")

project = "pyjack"
author = "Matteo Saccardi"
copyright = "2025–2026, Matteo Saccardi"
try:
    release = distribution_version("pyjack")
except PackageNotFoundError:
    release = "development"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.doctest",
]
autoclass_content = "both"
autodoc_member_order = "bysource"
autodoc_typehints = "none"
napoleon_numpy_docstring = True
napoleon_google_docstring = True
napoleon_use_ivar = True
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "alabaster"
html_title = "pyjack documentation"
html_logo = "_static/pyjack-logo.svg"
html_favicon = "_static/pyjack-icon.svg"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "description": "Resampling and error propagation in Python",
    "github_user": "MatteoSaccardi",
    "github_repo": "pyjack",
    "github_button": False,
    "logo_name": False,
}


def _format_existing_docstrings(app, what, name, obj, options, lines):
    """Render existing prose and raw LaTeX without changing library files."""
    for index, line in enumerate(lines):
        lines[index] = line.replace("`obs.mean`to", "`obs.mean` to")
        if line.strip() in {"Parameters:", "Notes:"}:
            lines[index] = lines[index].removesuffix(":")

    if name.endswith(".compute_pvalue"):
        where = next((i for i, line in enumerate(lines) if line.strip().startswith("where ")), None)
        if where is None or any(line.strip() == ".. math::" for line in lines):
            return
        equation = [
            "    " + line.strip().replace(r"\obs", r"\mathrm{obs}")
            for line in lines[1:where] if line.strip()
        ]
        density = lines[where].strip()[6:].replace("exp{", r"\exp{")
        lines[:] = [lines[0], "", ".. math::", "", *equation, "", f"where :math:`{density}`."]


def setup(app):
    app.connect("autodoc-process-docstring", _format_existing_docstrings, priority=450)
