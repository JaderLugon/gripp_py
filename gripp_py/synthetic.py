# synthetic.py
import sys
import numpy as np
from .read_write import change_parm
from .runner import run_direct_model, read_result

def _dbg(config, msg: str):
    if bool(getattr(config, 'stream_output', False)) or bool(getattr(config, 'verbose', False)):
        try:
            for s in (getattr(sys, '__stdout__', None), sys.stdout):
                if s:
                    s.write(msg + "\n")
                    s.flush()
        except Exception:
            pass

def synthetic(config, parm, sigma):
    _dbg(config, f"[DEBUG] synthetic: aplicando parâmetros = {list(parm)}")
    change_parm(config, list(parm))
    _dbg(config, "[DEBUG] synthetic: executando modelo direto para gerar y_true...")
    run_direct_model(config)
    _dbg(config, "[DEBUG] synthetic: lendo RESULT e aplicando ruído...")
    result = read_result(config)
    noise = np.random.normal(0, sigma, size=result.shape)
    return result * (1 + noise)
