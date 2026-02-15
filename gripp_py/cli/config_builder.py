"""Build GRIPPConfig from CLI arguments."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Tuple

from ..config import GRIPPConfig


def load_config(config_file: str) -> Dict[str, Any]:
    """Carrega configuração de arquivo JSON."""
    with open(config_file, "r", encoding="utf-8") as f:
        return json.load(f)


def create_config_from_args(args) -> Tuple[GRIPPConfig, List[Dict[str, Any]]]:
    """Cria configuração a partir dos argumentos da linha de comando."""
    config = GRIPPConfig()

    # Parse parâmetros
    param_list: List[Dict[str, Any]] = []
    for i in range(args.n_params):
        param = {
            "file": args.files[i],
            "name": args.names[i] if args.names else f"p{i+1}",
            "init": float(args.init_vals[i]),
            "min": float(args.min_vals[i]),
            "max": float(args.max_vals[i]),
            "estimate": True,
            "mode": args.modes[i] if args.modes else "Palavra-chave",
            "is_vector": args.is_vector[i].lower() == "true" if args.is_vector else False,
            "assign_separator": args.assign_separators[i] if args.assign_separators else " = ",
            "vector_separator": args.vector_separators[i] if args.vector_separators else ";",
            "vector_index": int(args.vector_indices[i]) if args.vector_indices else 1,
            "line": int(args.lines[i]) if args.lines else 1,
        }
        param_list.append(param)

    # Configuração do GRIPP
    config.file_name = [p["file"] for p in param_list]
    config.folder_name = ["wd"] * len(param_list)
    config.parm_name = [p["name"] for p in param_list]
    config.line_number = [p["line"] for p in param_list]
    config.parm_type = [1 if p["mode"] == "Palavra-chave" else 2 for p in param_list]
    config.is_vector = [p["is_vector"] for p in param_list]
    config.attrib_str = [p["assign_separator"] for p in param_list]
    config.vector_sep = [p["vector_separator"] for p in param_list]
    config.parm_vector = [p["vector_index"] for p in param_list]
    config.parm_min = [p["min"] for p in param_list]
    config.parm_max = [p["max"] for p in param_list]
    config.command = args.command
    config.result = args.result
    config.target = args.target
    config.ppdif = args.ppdif
    config.sensitivity_method = str(getattr(args, "sens_method", "central")).lower()

    # Aceita 'raw' como alias, mas o nome correto é 'jacobian'
    _scale = str(getattr(args, "sens_scale", "jacobian")).lower()
    config.sensitivity_scale = "jacobian" if _scale == "raw" else _scale

    # Transparência (v8+): histórico de custo por avaliação em CSV
    try:
        config._cost_history = []
    except Exception:
        pass
    try:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        config.cost_history_path = f"cost_history_{ts}.csv"
    except Exception:
        pass

    # Reinicia contador global de avaliações
    try:
        from .. import cost as _cost_mod

        _cost_mod.call_counter = 0
    except Exception:
        pass

    return config, param_list
