"""
Exemplo de uso da função run_inverse_problem via importação.

Este script demonstra como resolver um problema inverso usando o GRIPP
diretamente como uma biblioteca Python, sem usar a interface CLI.

O problema inverso consiste em encontrar valores ótimos de parâmetros que
minimizam a função de custo (diferença entre modelo e dados observados).

Fluxo:
    1. Carregar configuração do arquivo JSON
    2. Extrair parâmetros da configuração
    3. Executar solver de otimização
    4. Salvar e exibir solução encontrada

Arquivos gerados:
    - solucao_inversa_importacao.txt: contém valores dos parâmetros estimados e custo final
"""

import json
import os
from pathlib import Path

from gripp_py.config import GRIPPConfig
from gripp_py.cost import cost


def main():
    """
    Executa o fluxo completo de resolução de problema inverso.

    Esta função:
        1. Navega para o diretório de exemplos CLI
        2. Carrega a configuração do arquivo JSON
        3. Extrai valores iniciais e configuração do solver
        4. Executa o solver escolhido
        5. Salva resultados em arquivo
        6. Apresenta dados no console
    """
    # 1: Localizar diretório de exemplos CLI e navegar até lá

    importing_dir = Path(__file__).parent.resolve()
    cli_dir = importing_dir.parent / "cli"

    original_dir = os.getcwd()

    try:
        os.chdir(cli_dir)

        # 2: Carregar configuração do arquivo JSON

        config_file = "gripp_config_teste_1.json"
        config = GRIPPConfig.from_json(config_file)

        # 3: Extrair parâmetros da configuração

        with open(config_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        param_list = data.get("param_list", [])
        init_vals = [p.get("init", 0.0) for p in param_list]
        main_values = data.get("main_values", {})
        
        solver = main_values.get("-SOLVER-", "L-BFGS-B")
        solver_config_str = main_values.get("-SOLVER_CONFIG-", "{}")

        # Processar configuração do solver
        solver_config = {}
        if solver_config_str and solver_config_str != "{}":
            solver_config = json.loads(solver_config_str)

        # 4: Executar solver de otimização

        print(f"Resolvendo problema inverso com {solver}...")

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
            parametros_estimados = es.result.xbest
            custo_final = es.result.fbest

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
            parametros_estimados = result_obj.x
            custo_final = result_obj.fun

        elif solver == "Luus-Jaakola":
            from gripp_py.luus_jaakola import luus_jaakola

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
            parametros_estimados = result["x"]
            custo_final = result["fun"]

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
            parametros_estimados = result_obj.x
            custo_final = result_obj.fun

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
            parametros_estimados = result_obj.x
            custo_final = result_obj.fun

        # 5: Salvar resultados em arquivo

        out_file = importing_dir / "solucao_inversa_importacao.txt"

        with open(out_file, "w", encoding="utf-8") as f:
            f.write("SOLUÇÃO DO PROBLEMA INVERSO\n")
            f.write(f"Método: {solver}\n")
            parm_names = [p.get("name", f"param_{i}") for i, p in enumerate(param_list)]
            for i, name in enumerate(parm_names):
                f.write(f"{name}: {parametros_estimados[i]:.6f}\n")
            f.write(f"Custo final: {custo_final:.6e}\n")

        # 6: Apresentar dados no console

        print("\n🎯 SOLUÇÃO DO PROBLEMA INVERSO")
        print(f"   Método: {solver}")
        parm_names = [p.get("name", f"param_{i}") for i, p in enumerate(param_list)]
        for i, name in enumerate(parm_names):
            print(f"   {name}: {parametros_estimados[i]:.6f}")
        print(f"   Custo final: {custo_final:.6e}")

        print(f"\nArquivo gerado:")
        print(f"  - {out_file}")

    finally:
        # Restaurar diretório original
        os.chdir(original_dir)


if __name__ == "__main__":
    """
    Este é o ponto de entrada do script.

    Ao executar:
        python inverse.py

    ou

        python -m gripp_py.examples.importing.inverse

    A função main() será executada, disparando todo o processo de resolução
    do problema inverso.
    """
    main()
