"""Example setup handler."""

from __future__ import annotations

import shutil
from pathlib import Path
from importlib import resources


def setup_examples() -> None:
    """Copia a pasta de exemplos filtrando arquivos desnecessários."""
    try:
        pkg_path = resources.files("gripp_py").joinpath("examples")
        dest_path = Path.cwd() / "examples"

        # Define o que deve ser ignorado na cópia
        # ignore_patterns aceita múltiplos padrões (wildcards)
        ignore_patterns = shutil.ignore_patterns("__pycache__", "__init__.py", "*.pyc")

        shutil.copytree(pkg_path, dest_path, dirs_exist_ok=True, ignore=ignore_patterns)

        print(f"✅ Exemplos exportados para: {dest_path}")
    except Exception as e:
        print(f"❌ Erro ao exportar exemplos: {e}")
