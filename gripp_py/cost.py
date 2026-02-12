"""cost.py

Função objetivo (custo) usada em modos COST/INVERSE e indiretamente por solvers.

Melhorias importantes para transparência/estudo:
- mantém um histórico em memória (config._cost_history)
- opcionalmente grava um CSV por avaliação (config.cost_history_path)

O histórico em arquivo ajuda a gerar gráficos pós-execução e a auditar o que foi
avaliado, mesmo se a execução for interrompida.
"""

from __future__ import annotations

import csv
import os
import threading

import numpy as np

from .read_write import change_parm
from .runner import run_direct_model, read_result, read_target, ensure_same_shape

# Contador global (útil para debug)
call_counter = 0

_history_lock = threading.Lock()


def _append_history_file(config, parm, valor_custo: float) -> None:
    """Grava uma linha no CSV de histórico de custo, se habilitado."""
    path = getattr(config, "cost_history_path", None)
    if not path:
        return

    try:
        path = str(path)
        # garante pasta
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)

        names = getattr(config, "parm_name", [])
        header = ["eval_id", "cost"] + [str(nm or f"p{i+1}") for i, nm in enumerate(names[: len(parm)])]

        with _history_lock:
            write_header = (not os.path.exists(path)) or (os.path.getsize(path) == 0)
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if write_header:
                    w.writerow(header)
                w.writerow([call_counter, float(valor_custo)] + [float(x) for x in parm])
    except Exception:
        # nunca falhar a execução por causa do log
        return

def _format_parms(parm, config):
    names = getattr(config, "parm_name", [])
    parts = []
    for i, v in enumerate(parm):
        nm = names[i] if i < len(names) and names[i] else f"p{i+1}"
        try:
            parts.append(f"{nm}={float(v):.6g}")
        except Exception:
            parts.append(f"{nm}={v}")
    return ", ".join(parts)

def cost(parm, config):
    global call_counter
    call_counter += 1

    # Allow GUI/CLI to cancel long solves. The solver will stop on the next
    # objective evaluation.
    cancel_event = getattr(config, "cancel_event", None)
    if cancel_event is not None and getattr(cancel_event, "is_set", lambda: False)():
        raise RuntimeError("Execução cancelada pelo usuário.")

    # Keep an in-memory history for plots/reports (if enabled)
    hist = getattr(config, "_cost_history", None)
    if hist is None:
        try:
            setattr(config, "_cost_history", [])
        except Exception:
            pass

    verbose = getattr(config, "verbose", True)
    if verbose:
        print(f"[{call_counter}] Avaliando custo para parâmetros: {_format_parms(parm, config)}", flush=True)

    # 1) Atualiza parâmetros em arquivo(s)
    change_parm(config, list(parm))

    # 2) Executa modelo direto
    run_direct_model(config)

    # 3) Lê e compara
    result = read_result(config)
    target = read_target(config)
    ensure_same_shape(result, target)

    valor_custo = float(np.sum((result - target) ** 2))
    # Append to history if possible
    try:
        getattr(config, "_cost_history", []).append(valor_custo)
    except Exception:
        pass

    # Append to persistent history (CSV), if enabled
    _append_history_file(config, parm, valor_custo)
    if verbose:
        print(f"Custo = {valor_custo:.6e}", flush=True)
    return valor_custo
