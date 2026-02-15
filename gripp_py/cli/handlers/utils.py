"""Shared CLI handler utilities."""

from __future__ import annotations

import json

from ...read_write import restore_originals


def parse_solver_config(raw: str | None) -> dict:
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except Exception as exc:
        raise ValueError(f"Configuração do solver inválida (JSON): {exc}") from exc


def finalize_run(config) -> None:
    """Garantia de restauração dos arquivos de entrada."""
    try:
        restore_originals(config)
    except Exception:
        pass
