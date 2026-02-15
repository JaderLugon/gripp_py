"""Sensitivity handler."""

from __future__ import annotations

import numpy as np

from ...sensitivity import (
    dimensionless_sensitivity,
    gradient_cost,
    jacobian_y,
    normalize_sensitivity_method,
    sensitivity,
)


def run_sensitivity(config, init_vals) -> None:
    """Calcula Jacobiano, gradiente do custo e sensibilidade adimensional."""
    method = getattr(config, "sensitivity_method", "central")
    method_norm = normalize_sensitivity_method(method)
    jac_method = "central" if method_norm == "gripp_r_method" else method_norm
    scale = getattr(config, "sensitivity_scale", "jacobian")
    ppdif = float(getattr(config, "ppdif", 1.0))
    print(f"Calculando sensibilidade: method={method} | matriz={scale} | ppdif={ppdif}%")

    J, y_ref = jacobian_y(
        config,
        init_vals,
        method=jac_method,
        step_percent=ppdif,
        return_y_ref=True,
    )
    g = gradient_cost(config, init_vals, jac=J, y=y_ref)
    S_dim = dimensionless_sensitivity(config, init_vals, jac=J, y=y_ref)
    S = sensitivity(config, init_vals)

    np.savetxt("jacobian_y.txt", J)
    np.savetxt("gradient_cost.txt", g)
    np.savetxt("sens_dimensionless.txt", S_dim)
    np.savetxt("coeficientes_sensibilidade.txt", S)

    norms = np.linalg.norm(S, axis=0)

    theta0 = np.asarray(init_vals, dtype=float).reshape(-1)
    JTJ = S.T @ S
    sens_diag = np.diag(JTJ)  # diag(SᵀS) = ||S[:,i]||²
    sens_mod = theta0 * norms  # θ_i·||S[:,i]||₂

    # Arquivos extras (para publicar/diagnosticar)
    np.savetxt("jtj_sens.txt", JTJ)
    np.savetxt("sens_diag_jtj.txt", sens_diag)
    np.savetxt("sens_norms.txt", norms)
    np.savetxt("sens_mod.txt", sens_mod)

    with open("sensibilidade_info.txt", "w", encoding="utf-8") as f:
        f.write("SENSIBILIDADE (resumo)\n")
        f.write(f"method={method} | scale={scale} | ppdif={ppdif}%\n")
        f.write(f"Dimensões (y): {J.shape[0]} observações | Parâmetros: {J.shape[1]}\n")
        f.write("Normas das colunas (importância relativa):\n")
        names = list(getattr(config, "parm_name", []))
        for i, name in enumerate(names):
            f.write(f"  ||∂f/∂{name}|| = {norms[i]:.6e}\n")

        f.write("\nCoeficientes modificados de sensibilidade:\n")
        for i, name in enumerate(names):
            f.write(f"  {name}·||∂f/∂{name}|| = {sens_mod[i]:.6e}\n")

        f.write("\nDiagonal de SᵀS (coeficientes c_i):\n")
        for i, name in enumerate(names):
            f.write(f"  (SᵀS)_{{{name},{name}}} = {sens_diag[i]:.6e}\n")
        f.write("\nArquivos gerados:\n")
        f.write("  jacobian_y.txt\n")
        f.write("  gradient_cost.txt\n")
        f.write("  sens_dimensionless.txt\n")
        f.write("  coeficientes_sensibilidade.txt\n")

    print("📊 COEFICIENTES DE SENSIBILIDADE")
    print(f"   Dimensões: {S.shape[0]} observações × {S.shape[1]} parâmetros estimáveis")
    print("   Normas das colunas (importância relativa):")
    for i, name in enumerate(getattr(config, "parm_name", [])):
        print(f"   ‖∂f/∂{name}‖ = {norms[i]:.6e}")
    print("   Coeficientes Modificados de Sensibilidade:")
    for i, name in enumerate(getattr(config, "parm_name", [])):
        print(f"   {name}.‖∂f/∂{name}‖ = {sens_mod[i]:.6e}")
    print("")

    print("Arquivos gerados:")
    print("  - jacobian_y.txt")
    print("  - gradient_cost.txt")
    print("  - sens_dimensionless.txt")
    print("  - coeficientes_sensibilidade.txt")
    print("  - sensibilidade_info.txt")
