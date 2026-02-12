# sensitivity.py
from __future__ import annotations

from typing import Literal, Optional, Tuple

import numpy as np

from .read_write import change_parm
from .runner import run_direct_model, read_result, read_target, ensure_same_shape


SensitivityMethod = Literal["central", "forward", "backward", "gripp_r_method"]
# Nomes corretos para o que é retornado em `sensitivity()`:
#   - 'jacobian'      : Jacobiano dy/dθ (dividido pelo passo real)
#   - 'range'         : Normalizado pela faixa (Δy/(max-min))
#   - 'dimensionless' : Adimensional ((θ/y)·dy/dθ)
#
# Por compatibilidade, 'raw' é aceito como alias de 'jacobian'.
SensitivityScale = Literal["jacobian", "range", "dimensionless"]




def normalize_sensitivity_method(method: str) -> str:
    """Normaliza o nome do método de sensibilidade (case-insensitive).

    Aceita aliases com hífen/espaço e retorna uma string canônica:
    - 'central', 'forward', 'backward', 'gripp_r_method'
    """
    if method is None:
        return "central"
    m = str(method).strip().lower()
    # remove any UI annotations like '(...)'
    m = m.split('(')[0].split('（')[0].strip()
    m = m.replace("-", "_").replace(" ", "_")
    # compress multiple underscores
    while "__" in m:
        m = m.replace("__", "_")
    # aliases
    if (m.startswith("gripp_r_method") or "gripp_r_method" in m or m in ("gripp_r", "gripp_rmethod", "r_method", "grippmethod_r")):
        return "gripp_r_method"
    if m in ("central", "centre", "center"):
        return "central"
    if m in ("forward", "fwd", "progressiva", "progressive"):
        return "forward"
    if m in ("backward", "bwd", "regressiva", "retro", "regressive"):
        return "backward"
    return m


def sensitivity_gripp_r_method(config, parm_s):
    """Implementa exatamente a estratégia do arquivo original `gripp_py-main/sensitivity.py`.

    Estratégia (histórica / compatibilidade):
    - Passo nominal: delta = (PPDIF/100) * (max-min)
    - Clipping: theta_plus = min(theta + delta, max), theta_minus = max(theta - delta, min)
    - Matriz: S[:,i] = (y_plus - y_minus) / (max_i - min_i)
    - Para cada parâmetro: executa +, executa -, restaura theta e executa novamente (como no original).

    Retorna S (mm x nn).
    """
    nn = len(getattr(config, "file_name", []))
    theta = np.asarray(parm_s, dtype=float).copy()

    # Executa uma vez para obter mm (como no original)
    change_parm(config, theta.tolist())
    run_direct_model(config)
    y_ref = read_result(config)
    mm = len(y_ref)

    pmin = np.asarray(getattr(config, "parm_min", []), dtype=float)
    pmax = np.asarray(getattr(config, "parm_max", []), dtype=float)
    prange = pmax - pmin
    if np.any(prange == 0):
        bad = np.where(prange == 0)[0][0]
        raise ValueError(f"Parâmetro {getattr(config,'parm_name',[bad])[bad] if hasattr(config,'parm_name') else bad} tem min == max.")

    step_percent = float(getattr(config, "ppdif", 1.0))
    delta = (step_percent / 100.0) * prange
    th_plus_all = np.minimum(theta + delta, pmax)
    th_minus_all = np.maximum(theta - delta, pmin)

    S = np.zeros((mm, nn), dtype=float)

    for i in range(nn):
        aux_plus = theta.copy()
        aux_plus[i] = th_plus_all[i]
        change_parm(config, aux_plus.tolist())
        run_direct_model(config)
        y_plus = read_result(config)

        aux_minus = theta.copy()
        aux_minus[i] = th_minus_all[i]
        change_parm(config, aux_minus.tolist())
        run_direct_model(config)
        y_minus = read_result(config)

        # Restaura e executa novamente (comportamento idêntico ao original)
        change_parm(config, theta.tolist())
        run_direct_model(config)

        S[:, i] = (y_plus - y_minus) / prange[i]

    return S

def _eval_model(config, theta: np.ndarray) -> np.ndarray:
    """Executa o modelo para um vetor de parâmetros theta e retorna o vetor de saída y."""
    change_parm(config, theta.tolist())
    run_direct_model(config)
    return read_result(config)


def jacobian_y(
    config,
    parm_s,
    method: Optional[SensitivityMethod] = None,
    step_percent: Optional[float] = None,
    return_y_ref: bool = False,
    return_diagnostics: bool = False,
) -> Tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Calcula o Jacobiano J = dy/dθ por diferenças finitas (dividindo pelo PASSO REAL).

    - method: 'central' (padrão), 'forward' ou 'backward'
    - step_percent: usa (step_percent/100) * (max-min) como passo nominal
      (com clipping em [min,max] e denominação pelo passo real aplicado).
    - return_y_ref: se True, retorna (J, y_ref) onde y_ref = y(theta).

    Observações:
    - Se um parâmetro estiver muito perto de min/max e o passo central colapsar,
      o método faz fallback para uma diferença unilateral (quando possível).
    - Se min==max para algum parâmetro, lança ValueError.
    """
    method_in = method or getattr(config, "sensitivity_method", "central")
    method_norm = normalize_sensitivity_method(method_in)
    # 'GRIPP_R_METHOD' é um modo de compatibilidade do repositório original; para J=dy/dθ
    # usamos diferenças centrais (passo real). A matriz histórica é gerada por sensitivity_gripp_r_method().
    method = "central" if method_norm == "gripp_r_method" else method_norm
    if method not in ("central", "forward", "backward"):
        raise ValueError(f"Método de sensibilidade inválido: {method_in}. Válidos: central, forward, backward, GRIPP_R_METHOD")

    if step_percent is None:
        step_percent = float(getattr(config, "ppdif", 1.0))

    theta = np.asarray(parm_s, dtype=float).copy()
    nn = len(getattr(config, "file_name", []))
    if len(theta) != nn:
        raise ValueError(f"parm_s deve ter tamanho {nn}, mas recebeu {len(theta)}")

    pmin = np.asarray(getattr(config, "parm_min", []), dtype=float)
    pmax = np.asarray(getattr(config, "parm_max", []), dtype=float)
    if len(pmin) != nn or len(pmax) != nn:
        raise ValueError("config.parm_min/parm_max devem ter o mesmo tamanho de config.file_name")

    prange = pmax - pmin
    if np.any(prange == 0):
        bad = np.where(prange == 0)[0]
        names = getattr(config, "parm_name", [])
        label = ", ".join([names[i] if i < len(names) else f"p{i+1}" for i in bad])
        raise ValueError(f"Parâmetro(s) com min==max: {label}")

    # Passo nominal (pode ser reduzido por clipping)
    delta_nom = (float(step_percent) / 100.0) * prange

    # Executa referência uma vez
    y_ref = _eval_model(config, theta)
    mm = int(np.size(y_ref))
    y_ref = np.asarray(y_ref, dtype=float).reshape(-1)

    J = np.zeros((mm, nn), dtype=float)

    # Diagnósticos (úteis para explicar quando os gráficos parecem iguais)
    diag = None
    if return_diagnostics:
        diag = {
            "method_input": str(method_in) if "method_in" in locals() else str(method),
            "method_effective": str(method),
            "theta0": theta.copy(),
            "theta_plus": np.zeros(nn, dtype=float),
            "theta_minus": np.zeros(nn, dtype=float),
            "step_plus": np.zeros(nn, dtype=float),
            "step_minus": np.zeros(nn, dtype=float),
            "step_total": np.zeros(nn, dtype=float),
            "clipped_plus": np.zeros(nn, dtype=bool),
            "clipped_minus": np.zeros(nn, dtype=bool),
            "method_used": np.array(["" for _ in range(nn)], dtype=object),
            "asymmetry": np.full(nn, np.nan, dtype=float),
        }

    for i in range(nn):
        # Propostas com clipping
        th_plus = theta.copy()
        th_minus = theta.copy()
        raw_plus = theta[i] + delta_nom[i]
        raw_minus = theta[i] - delta_nom[i]
        th_plus[i] = min(raw_plus, pmax[i])
        th_minus[i] = max(raw_minus, pmin[i])

        if diag is not None:
            diag["theta_plus"][i] = th_plus[i]
            diag["theta_minus"][i] = th_minus[i]
            diag["step_plus"][i] = th_plus[i] - theta[i]
            diag["step_minus"][i] = theta[i] - th_minus[i]
            diag["step_total"][i] = th_plus[i] - th_minus[i]
            diag["clipped_plus"][i] = raw_plus > pmax[i]
            diag["clipped_minus"][i] = raw_minus < pmin[i]

        if method == "forward":
            denom = th_plus[i] - theta[i]
            if denom == 0:
                # Sem espaço para +delta; tenta backward
                denom_b = theta[i] - th_minus[i]
                if denom_b == 0:
                    J[:, i] = 0.0
                    if diag is not None:
                        diag["method_used"][i] = "forward->none"
                    continue
                y_minus = _eval_model(config, th_minus).reshape(-1)
                J[:, i] = (y_ref - y_minus) / denom_b
                if diag is not None:
                    diag["method_used"][i] = "forward->backward"
                continue
            y_plus = _eval_model(config, th_plus).reshape(-1)
            J[:, i] = (y_plus - y_ref) / denom
            if diag is not None:
                diag["method_used"][i] = "forward"

        elif method == "backward":
            denom = theta[i] - th_minus[i]
            if denom == 0:
                # Sem espaço para -delta; tenta forward
                denom_f = th_plus[i] - theta[i]
                if denom_f == 0:
                    J[:, i] = 0.0
                    if diag is not None:
                        diag["method_used"][i] = "backward->none"
                    continue
                y_plus = _eval_model(config, th_plus).reshape(-1)
                J[:, i] = (y_plus - y_ref) / denom_f
                if diag is not None:
                    diag["method_used"][i] = "backward->forward"
                continue
            y_minus = _eval_model(config, th_minus).reshape(-1)
            J[:, i] = (y_ref - y_minus) / denom
            if diag is not None:
                diag["method_used"][i] = "backward"

        else:  # central
            denom = th_plus[i] - th_minus[i]
            if denom == 0:
                # Fallback unilateral
                denom_f = th_plus[i] - theta[i]
                denom_b = theta[i] - th_minus[i]
                if denom_f != 0:
                    y_plus = _eval_model(config, th_plus).reshape(-1)
                    J[:, i] = (y_plus - y_ref) / denom_f
                    if diag is not None:
                        diag["method_used"][i] = "central->forward"
                elif denom_b != 0:
                    y_minus = _eval_model(config, th_minus).reshape(-1)
                    J[:, i] = (y_ref - y_minus) / denom_b
                    if diag is not None:
                        diag["method_used"][i] = "central->backward"
                else:
                    J[:, i] = 0.0
                    if diag is not None:
                        diag["method_used"][i] = "central->none"
                continue

            y_plus = _eval_model(config, th_plus).reshape(-1)
            y_minus = _eval_model(config, th_minus).reshape(-1)
            J[:, i] = (y_plus - y_minus) / denom

            if diag is not None:
                diag["method_used"][i] = "central"
                # Métrica simples de não-linearidade/assimetria (sem rodar mais simulações):
                # Compara derivadas forward e backward no mesmo ponto.
                denom_f = th_plus[i] - theta[i]
                denom_b = theta[i] - th_minus[i]
                if denom_f != 0 and denom_b != 0:
                    jf = (y_plus - y_ref) / denom_f
                    jb = (y_ref - y_minus) / denom_b
                    # ||jf - jb|| / (||Jc|| + eps)
                    num = float(np.linalg.norm(jf - jb))
                    den = float(np.linalg.norm(J[:, i])) + 1e-30
                    diag["asymmetry"][i] = num / den

    # Restaura parâmetros originais no(s) arquivo(s) (sem re-executar)
    change_parm(config, theta.tolist())

    if return_diagnostics:
        if return_y_ref:
            return J, y_ref, diag
        return J, diag

    if return_y_ref:
        return J, y_ref
    return J


def gradient_cost(
    config,
    parm_s,
    jac: Optional[np.ndarray] = None,
    y: Optional[np.ndarray] = None,
    target: Optional[np.ndarray] = None,
    method: Optional[SensitivityMethod] = None,
    step_percent: Optional[float] = None,
) -> np.ndarray:
    """Gradiente do custo SSE:  J(θ)=Σ_k (y_k(θ) - y*_k)^2

    ∇J(θ) = 2 * (dy/dθ)^T * (y - y*)

    Você pode fornecer:
    - jac: Jacobiano dy/dθ (mm x nn)
    - y: saída do modelo em θ (mm,)
    - target: observações y* (mm,)
    """
    if jac is None or y is None:
        jac2, y_ref = jacobian_y(
            config,
            parm_s,
            method=method_l,
            step_percent=step_percent,
            return_y_ref=True,
        )
        if jac is None:
            jac = jac2
        if y is None:
            y = y_ref

    y = np.asarray(y, dtype=float).reshape(-1)

    if target is None:
        target = read_target(config)
    target = np.asarray(target, dtype=float).reshape(-1)
    ensure_same_shape(y, target)

    r = y - target  # (mm,)
    grad = 2.0 * (np.asarray(jac, dtype=float).T @ r)  # (nn,)
    return grad


def dimensionless_sensitivity(
    config,
    parm_s,
    jac: Optional[np.ndarray] = None,
    y: Optional[np.ndarray] = None,
    method: Optional[SensitivityMethod] = None,
    step_percent: Optional[float] = None,
    eps: float = 1e-12,
) -> np.ndarray:
    """Sensibilidade adimensional: S_k,i = (θ_i / y_k) * ∂y_k/∂θ_i

    Usa eps para evitar divisão por zero em y_k ~ 0.
    """
    theta = np.asarray(parm_s, dtype=float).reshape(-1)
    if jac is None or y is None:
        jac2, y_ref = jacobian_y(
            config,
            parm_s,
            method=method_l,
            step_percent=step_percent,
            return_y_ref=True,
        )
        if jac is None:
            jac = jac2
        if y is None:
            y = y_ref

    y = np.asarray(y, dtype=float).reshape(-1)
    jac = np.asarray(jac, dtype=float)

    denom = np.where(np.abs(y) < eps, np.sign(y) * eps, y)
    # Broadcasting: (mm, nn) * (nn,) / (mm,)
    Sdim = jac * theta[None, :] / denom[:, None]
    return Sdim



def sensitivity(config, parm_s):
    """Interface compatível com versões anteriores.

    Retorna uma matriz segundo config.sensitivity_scale:
    - 'jacobian'     : Jacobiano dy/dθ (dividido pelo passo real)
    - 'range'        : Normalizado pela faixa (Δy/(max-min))
    - 'dimensionless': Adimensional ((θ/y)·dy/dθ)

    Compatibilidade:
    - 'raw' é aceito como alias de 'jacobian'
    - method='GRIPP_R_METHOD' ativa exatamente a estratégia do repositório original
      (S = (y_plus - y_minus)/(max-min) com restore+run por parâmetro).

    Configuráveis via:
      config.sensitivity_method  (central|forward|backward|GRIPP_R_METHOD)
      config.sensitivity_scale   (jacobian|range|dimensionless)
      config.ppdif               (% da faixa usado como passo nominal)

    Por padrão (se não definido): method='central', scale='jacobian'.
    """
    method = str(getattr(config, "sensitivity_method", "central") or "central").lower()
    # alias / compatibilidade
    if method == "gripp_r_method":
        method = "gripp_r_method"

    scale = str(getattr(config, "sensitivity_scale", "jacobian") or "jacobian").lower()
    if scale == "raw":
        scale = "jacobian"

    step_percent = float(getattr(config, "ppdif", 1.0))

    # Estratégia histórica do projeto original (compatibilidade total)
    if method == "gripp_r_method":
        return sensitivity_gripp_r_method(config, parm_s)

    J, y_ref = jacobian_y(config, parm_s, method=method, step_percent=step_percent, return_y_ref=True)

    if scale == "jacobian":
        return J

    if scale == "dimensionless":
        return dimensionless_sensitivity(config, parm_s, jac=J, y=y_ref)

    if scale == "range":
        # Histórico: S = (y_plus - y_minus)/(max-min)
        # Como J = (y_plus - y_minus)/(theta_plus - theta_minus),
        # então S = J * (theta_plus - theta_minus)/(max-min) por coluna.
        theta = np.asarray(parm_s, dtype=float).copy()
        pmin = np.asarray(getattr(config, "parm_min", []), dtype=float)
        pmax = np.asarray(getattr(config, "parm_max", []), dtype=float)
        prange = pmax - pmin
        delta_nom = (step_percent / 100.0) * prange
        th_plus = np.minimum(theta + delta_nom, pmax)
        th_minus = np.maximum(theta - delta_nom, pmin)
        denom_step = th_plus - th_minus  # (nn,)
        with np.errstate(divide="ignore", invalid="ignore"):
            scale_col = np.where(prange != 0, denom_step / prange, 0.0)
        return J * scale_col[None, :]

    raise ValueError(f"config.sensitivity_scale inválido: {scale}")
