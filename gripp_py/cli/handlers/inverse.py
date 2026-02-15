"""Inverse problem handler."""

from __future__ import annotations

from ...cost import cost
from ...luus_jaakola import luus_jaakola


def run_inverse_problem(config, init_vals, solver: str = "L-BFGS-B", solver_config=None) -> None:
    """Resolve problema inverso e salva resultado."""
    print(f"Resolvendo problema inverso com {solver}...")

    if solver_config is None:
        solver_config = {}

    if solver == "CMA-ES":
        import cma

        opts = cma.CMAOptions()
        opts["bounds"] = [config.parm_min, config.parm_max]
        opts["maxfevals"] = solver_config.get("maxfevals", 300)
        es = cma.CMAEvolutionStrategy(init_vals, 0.3, opts)
        while not es.stop():
            X = es.ask()
            fit = [cost(x.tolist(), config) for x in X]
            es.tell(X, fit)
        result = {"x": es.result.xbest, "fun": es.result.fbest}

    elif solver == "Differential Evolution":
        from scipy.optimize import differential_evolution

        de_config = {
            "maxiter": solver_config.get("maxiter", 100),
            "popsize": solver_config.get("popsize", 15),
            "seed": 42,
        }
        result_obj = differential_evolution(
            lambda x: cost(x.tolist(), config),
            bounds=list(zip(config.parm_min, config.parm_max)),
            **de_config,
        )
        result = {"x": result_obj.x, "fun": result_obj.fun}

    elif solver == "Luus-Jaakola":
        lj_config = {
            "max_iter": solver_config.get("max_iter", 500),
            "reduction_factor": solver_config.get("reduction_factor", 0.95),
            "seed": 42,
        }
        result = luus_jaakola(
            lambda x: cost(x.tolist(), config),
            bounds=list(zip(config.parm_min, config.parm_max)),
            x0=init_vals,
            **lj_config,
        )

    elif solver == "Dual Annealing":
        from scipy.optimize import dual_annealing

        da_config = {
            "maxiter": solver_config.get("maxiter", 200),
            "seed": 42,
        }
        result_obj = dual_annealing(
            lambda x: cost(x.tolist(), config),
            bounds=list(zip(config.parm_min, config.parm_max)),
            x0=init_vals,
            **da_config,
        )
        result = {"x": result_obj.x, "fun": result_obj.fun}

    else:  # L-BFGS-B
        from scipy.optimize import minimize

        lbfgs_config = {"maxiter": solver_config.get("maxiter", 100)}
        result_obj = minimize(
            lambda x: cost(x.tolist(), config),
            x0=init_vals,
            bounds=list(zip(config.parm_min, config.parm_max)),
            method="L-BFGS-B",
            options=lbfgs_config,
        )
        result = {"x": result_obj.x, "fun": result_obj.fun}

    print("SOLUÇÃO DO PROBLEMA INVERSO")
    for i, name in enumerate(config.parm_name):
        print(f"   {name}: {result['x'][i]:.6f}")
    print(f"   Custo final: {result['fun']:.6e}")

    # Salva solução
    with open("solucao_inversa.txt", "w", encoding="utf-8") as f:
        f.write("SOLUÇÃO DO PROBLEMA INVERSO\n")
        f.write(f"Método: {solver}\n")
        for i, name in enumerate(config.parm_name):
            f.write(f"{name}: {result['x'][i]:.6f}\n")
        f.write(f"Custo final: {result['fun']:.6e}\n")

    print("Solução salva em: solucao_inversa.txt")
