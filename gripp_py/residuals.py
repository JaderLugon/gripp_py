# residuals.py
from .read_write import change_parm
from .runner import run_direct_model, read_result, read_target, ensure_same_shape

def residuals(parm, config):
    """Retorna o vetor de resíduos (observado - simulado)."""
    change_parm(config, list(parm))
    run_direct_model(config)

    result = read_result(config)
    target = read_target(config)
    ensure_same_shape(result, target)

    return target - result  # observado - simulado
