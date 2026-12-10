"""Dependency-free notebook execution used by the tutorial notebooks.

The environment deliberately has no nbformat/nbclient/nbconvert installed.
This module executes the code cells of a notebook in order, in one shared
namespace, and stores nbformat-compatible outputs: stdout streams, the repr of
a trailing expression, error tracebacks, and any figures left open by matplotlib.

It is used by ``tests/test_notebooks.py`` to keep every notebook runnable, and
by the one-off generator that saved the notebooks with their outputs.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import traceback
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def make_notebook(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a minimal nbformat-4.4 notebook from markdown/code cell dicts."""
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "file_extension": ".py",
                "mimetype": "text/x-python",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }


def markdown(source: str) -> dict[str, Any]:
    """Create a markdown cell from a string."""
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.strip("\n").splitlines(keepends=True),
    }


def code(source: str) -> dict[str, Any]:
    """Create an unexecuted code cell from a string."""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip("\n").splitlines(keepends=True),
    }


def execute_notebook(
    notebook: dict[str, Any], *, namespace: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Execute every code cell in order and attach captured outputs in place.

    Returns the same notebook dict, so the caller can write it to disk with the
    executed outputs.  Any cell error is recorded as an ``error`` output and
    re-raised, so a broken notebook never passes silently.
    """
    ns: dict[str, Any] = dict(namespace or {})
    ns.setdefault("__name__", "__main__")
    counter = 0
    error: Exception | None = None

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        counter += 1
        cell["execution_count"] = counter
        source = "".join(cell["source"])
        outputs: list[dict[str, Any]] = []
        text = io.StringIO()

        try:
            tree = ast.parse(source)
            last = tree.body[-1] if tree.body else None
            with contextlib.redirect_stdout(text):
                if isinstance(last, ast.Expr):
                    body = ast.Module(body=tree.body[:-1], type_ignores=[])
                    exec(compile(body, "<notebook-cell>", "exec"), ns)
                    value = eval(
                        compile(ast.Expression(last.value), "<notebook-cell>", "eval"),
                        ns,
                    )
                    if value is not None:
                        outputs.append(
                            {
                                "output_type": "execute_result",
                                "data": {"text/plain": repr(value)},
                                "metadata": {},
                                "execution_count": counter,
                            }
                        )
                else:
                    exec(compile(tree, "<notebook-cell>", "exec"), ns)
        except Exception as exc:  # pragma: no cover - exercised by tests
            outputs.append(
                {
                    "output_type": "error",
                    "ename": type(exc).__name__,
                    "evalue": str(exc),
                    "traceback": traceback.format_exc().splitlines(keepends=True),
                }
            )
            error = exc

        stdout = text.getvalue()
        if stdout:
            outputs.append(
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": stdout.splitlines(keepends=True),
                }
            )

        for number in list(plt.get_fignums()):
            figure = plt.figure(number)
            image = io.BytesIO()
            figure.savefig(image, format="png", bbox_inches="tight")
            plt.close(figure)
            outputs.append(
                {
                    "output_type": "display_data",
                    "data": {
                        "image/png": base64.b64encode(image.getvalue()).decode("ascii")
                    },
                    "metadata": {},
                }
            )

        cell["outputs"] = outputs
        if error is not None:
            break

    if error is not None:  # pragma: no cover - exercised by tests
        raise RuntimeError(f"Notebook cell {counter} failed") from error
    return notebook


def load_notebook(path: Path) -> dict[str, Any]:
    """Load a notebook JSON file."""
    import json

    return json.loads(Path(path).read_text(encoding="utf-8"))
