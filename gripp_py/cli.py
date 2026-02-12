#!/usr/bin/env python3
# gripp_cli.py
# Interface de linha de comando para gripp_py
# Permite executar todas as rotinas sem GUI

import argparse
import json
import numpy as np
import shutil
import os
from pathlib import Path
from importlib import resources

from datetime import datetime
from .config import GRIPPConfig
from .read_write import change_parm, restore_originals
from .cost import cost
from .sensitivity import sensitivity, jacobian_y, gradient_cost, dimensionless_sensitivity, normalize_sensitivity_method
from .synthetic import synthetic
from .luus_jaakola import luus_jaakola

def load_config(config_file):
    """Carrega configuração de arquivo JSON."""
    with open(config_file, 'r') as f:
        return json.load(f)

def create_config_from_args(args):
    """Cria configuração a partir dos argumentos da linha de comando."""
    config = GRIPPConfig()
    
    # Parse parâmetros
    param_list = []
    for i in range(args.n_params):
        param = {
            "file": args.files[i],
            "name": args.names[i] if args.names else f"p{i+1}",
            "init": float(args.init_vals[i]),
            "min": float(args.min_vals[i]),
            "max": float(args.max_vals[i]),
            "estimate": True,
            "mode": args.modes[i] if args.modes else "Palavra-chave",
            "is_vector": args.is_vector[i].lower() == 'true' if args.is_vector else False,
            "assign_separator": args.assign_separators[i] if args.assign_separators else " = ",
            "vector_separator": args.vector_separators[i] if args.vector_separators else ";",
            "vector_index": int(args.vector_indices[i]) if args.vector_indices else 1,
            "line": int(args.lines[i]) if args.lines else 1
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
    config.sensitivity_method = str(getattr(args, 'sens_method', 'central')).lower()
    # Aceita 'raw' como alias, mas o nome correto é 'jacobian'
    _scale = str(getattr(args, 'sens_scale', 'jacobian')).lower()
    config.sensitivity_scale = 'jacobian' if _scale == 'raw' else _scale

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
        import cost as _cost_mod
        _cost_mod.call_counter = 0
    except Exception:
        pass
    
    return config, param_list

def run_synthetic(config, true_vals, sigma, output_file="alvo_sintetico.txt"):
    """Gera dados sintéticos e salva resultado."""
    print("Gerando dados sintéticos...")
    synth = synthetic(config, true_vals, sigma)
    np.savetxt(output_file, synth, fmt="%.6f")
    
    # Salva metadados
    with open("dados_sinteticos_info.txt", "w") as f:
        f.write("DADOS SINTÉTICOS\n")
        f.write(f"Parâmetros verdadeiros: {true_vals}\n")
        f.write(f"Desvio do ruído: {sigma*100:.2f}%\n")
        f.write(f"Arquivo de dados: {output_file}\n")
        f.write(f"Primeiros valores: {synth[:5]}\n")
    
    print(f"Dados sintéticos salvos em: {output_file}")
    print(f"Primeiros valores: {synth[:5]}")
    print("Metadados salvos em: dados_sinteticos_info.txt")

def run_cost(config, init_vals):
    """Calcula função de custo e salva resultado."""
    print("Calculando função de custo...")
    c = cost(init_vals, config)
    
    # Salva em arquivo
    with open("custo.txt", "w") as f:
        f.write("FUNÇÃO DE CUSTO\n")
        f.write(f"Valor: {c:.6e}\n")
        f.write(f"Parâmetros usados: {init_vals}\n")
    
    print(f"Custo = {c:.6e}")
    print(f"Parâmetros usados: {init_vals}")
    print("Resultado salvo em: custo.txt")

def run_sensitivity(config, init_vals):
    """Calcula Jacobiano, gradiente do custo e sensibilidade adimensional.

    Arquivos gerados:
    - jacobian_y.txt
    - gradient_cost.txt
    - sens_dimensionless.txt
    - coeficientes_sensibilidade.txt  (matriz conforme config.sensitivity_scale)
    - sensibilidade_info.txt         (resumo)
    """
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
    JTJ = (S.T @ S)
    sens_diag = np.diag(JTJ)          # diag(SᵀS) = ||S[:,i]||²
    sens_mod = theta0 * norms          # θ_i·||S[:,i]||₂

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

def run_inverse_problem(config, init_vals, solver="L-BFGS-B", solver_config=None):
    """Resolve problema inverso e salva resultado."""
    print(f"Resolvendo problema inverso com {solver}...")
    
    if solver_config is None:
        solver_config = {}
    
    if solver == "CMA-ES":
        import cma
        opts = cma.CMAOptions()
        opts['bounds'] = [config.parm_min, config.parm_max]
        opts['maxfevals'] = solver_config.get('maxfevals', 300)
        es = cma.CMAEvolutionStrategy(init_vals, 0.3, opts)
        while not es.stop():
            X = es.ask()
            fit = [cost(x.tolist(), config) for x in X]
            es.tell(X, fit)
        result = {'x': es.result.xbest, 'fun': es.result.fbest}
        
    elif solver == "Differential Evolution":
        from scipy.optimize import differential_evolution
        de_config = {
            'maxiter': solver_config.get('maxiter', 100),
            'popsize': solver_config.get('popsize', 15),
            'seed': 42
        }
        result_obj = differential_evolution(
            lambda x: cost(x.tolist(), config),
            bounds=list(zip(config.parm_min, config.parm_max)),
            **de_config
        )
        result = {'x': result_obj.x, 'fun': result_obj.fun}
        
    elif solver == "Luus-Jaakola":
        lj_config = {
            'max_iter': solver_config.get('max_iter', 500),
            'reduction_factor': solver_config.get('reduction_factor', 0.95),
            'seed': 42
        }
        result = luus_jaakola(
            lambda x: cost(x.tolist(), config),
            bounds=list(zip(config.parm_min, config.parm_max)),
            x0=init_vals, **lj_config
        )
        
    elif solver == "Dual Annealing":
        from scipy.optimize import dual_annealing
        da_config = {
            'maxiter': solver_config.get('maxiter', 200),
            'seed': 42
        }
        result_obj = dual_annealing(
            lambda x: cost(x.tolist(), config),
            bounds=list(zip(config.parm_min, config.parm_max)),
            x0=init_vals, **da_config
        )
        result = {'x': result_obj.x, 'fun': result_obj.fun}
        
    else:  # L-BFGS-B
        from scipy.optimize import minimize
        lbfgs_config = {
            'maxiter': solver_config.get('maxiter', 100)
        }
        result_obj = minimize(
            lambda x: cost(x.tolist(), config),
            x0=init_vals,
            bounds=list(zip(config.parm_min, config.parm_max)),
            method='L-BFGS-B', options=lbfgs_config
        )
        result = {'x': result_obj.x, 'fun': result_obj.fun}
    
    print("SOLUÇÃO DO PROBLEMA INVERSO")
    for i, name in enumerate(config.parm_name):
        print(f"   {name}: {result['x'][i]:.6f}")
    print(f"   Custo final: {result['fun']:.6e}")
    
    # Salva solução
    with open("solucao_inversa.txt", "w") as f:
        f.write("SOLUÇÃO DO PROBLEMA INVERSO\n")
        f.write(f"Método: {solver}\n")
        for i, name in enumerate(config.parm_name):
            f.write(f"{name}: {result['x'][i]:.6f}\n")
        f.write(f"Custo final: {result['fun']:.6e}\n")
    
    print("Solução salva em: solucao_inversa.txt")

def setup_examples():
    """Copia a pasta de exemplos filtrando arquivos desnecessários."""
    try:
        pkg_path = resources.files("gripp_py").joinpath("examples")
        dest_path = Path.cwd() / "examples"
        
        # Define o que deve ser ignorado na cópia
        # ignore_patterns aceita múltiplos padrões (wildcards)
        ignore_func = shutil.ignore_patterns("__pycache__", "__init__.py", "*.pyc")
        
        shutil.copytree(pkg_path, dest_path, dirs_exist_ok=True, ignore=ignore_func)
        
        print(f"✅ Exemplos exportados para: {dest_path}")
    except Exception as e:
        print(f"❌ Erro ao exportar exemplos: {e}")

def main():
    parser = argparse.ArgumentParser(
        description='gripp_py - Plataforma para Problemas Inversos (CLI)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""

Exemplos (⚠️ IMPORTANTE: execute estes comandos dentro da pasta 'examples'. Se não tiver os arquivos, use o comando --setup-examples para criar uma pasta de exemplos com os arquivos necessários):

1. Gerar dados sintéticos:
   gripp --mode synthetic \\
        --n-params 3 \\
        --files input.txt input.txt input.txt \\
        --names A B C \\
        --init-vals 0.5 1.0 40.0 \\
        --min-vals 0.0 0.0 0.0 \\
        --max-vals 2.0 5.0 100.0 \\
        --true-vals 1.0 3.0 50.0 \\
        --sigma 2.0 \\
        --command "python direct_model_1.py"

2. Calcular custo:
   gripp --mode cost \\
        --n-params 3 \\
        --files input.txt input.txt input.txt \\
        --names A B C \\
        --init-vals 0.5 1.0 40.0 \\
        --min-vals 0.0 0.0 0.0 \\
        --max-vals 2.0 5.0 100.0 \\
        --command "python direct_model_1.py"

3. Coeficientes de sensibilidade:
   gripp --mode sensitivity \\
        --n-params 3 \\
        --files input.txt input.txt input.txt \\
        --names A B C \\
        --init-vals 0.5 1.0 40.0 \\
        --min-vals 0.0 0.0 0.0 \\
        --max-vals 2.0 5.0 100.0 \\
        --command "python direct_model_1.py"

4. Resolver problema inverso:
   gripp --mode inverse \\
        --n-params 3 \\
        --files input.txt input.txt input.txt \\
        --names A B C \\
        --init-vals 0.5 1.0 40.0 \\
        --min-vals 0.0 0.0 0.0 \\
        --max-vals 2.0 5.0 100.0 \\
        --command "python direct_model_1.py" \\
        --solver "CMA-ES" \\
        --solver-config '{"maxfevals":500}'

5. Parâmetro vetorial (ex: coeficientes = 0.1, 7.0, 50.0):
   gripp --mode inverse \\
        --n-params 3 \\
        --files input_3.txt input_3.txt input_3.txt \\
        --names coeficientes coeficientes coeficientes \\
        --modes "Palavra-chave" "Palavra-chave" "Palavra-chave" \\
        --is-vector true true true \\
        --assign-separators "=" "=" "=" \\
        --vector-separators "," "," "," \\
        --vector-indices 1 2 3 \\
        --init-vals 0.1 7.0 50.0 \\
        --min-vals 0.0 0.0 0.0 \\
        --max-vals 1.0 10.0 100.0 \\
        --command "python direct_model_3.py"
"""
    )
    parser.add_argument('--setup-examples', action='store_true', 
                    help='Cria uma pasta com arquivos de exemplo no diretório atual')
    
    # Modo de operação
    parser.add_argument('--mode', choices=['synthetic', 'cost', 'sensitivity', 'inverse'], 
                   help='Modo de operação')
    
    # Arquivo de configuração (opcional)
    parser.add_argument('--config', help='Arquivo JSON com configuração completa (opcional)')
    
    # Parâmetros básicos
    parser.add_argument('--n-params', type=int, help='Número de parâmetros')
    parser.add_argument('--files', nargs='+', help='Arquivos de entrada')
    parser.add_argument('--names', nargs='+', help='Nomes dos parâmetros')
    parser.add_argument('--init-vals', nargs='+', help='Valores iniciais')
    parser.add_argument('--min-vals', nargs='+', help='Limites mínimos')
    parser.add_argument('--max-vals', nargs='+', help='Limites máximos')
    parser.add_argument('--modes', nargs='+', choices=['Palavra-chave', 'Número da linha'], 
                       help='Modos de atribuição')
    parser.add_argument('--is-vector', nargs='+', 
                       help='Indicador se é vetor (true/false)')
    parser.add_argument('--assign-separators', nargs='+', help='Separadores de atribuição')
    parser.add_argument('--vector-separators', nargs='+', help='Separadores de vetor')
    parser.add_argument('--vector-indices', nargs='+', help='Índices de elementos vetoriais')
    parser.add_argument('--lines', nargs='+', help='Números de linha (1-based)')
    
    # Configuração geral
    parser.add_argument('--command', default='python direct_model_1.py', help='Comando do modelo direto')
    parser.add_argument('--result', default='result.dat', help='Arquivo de resultado')
    parser.add_argument('--target', default='alvo_sintetico.txt', help='Arquivo alvo')
    parser.add_argument('--ppdif', type=float, default=1.0, help='Perturbação para sensibilidade (%%)')
    parser.add_argument('--sens-method', dest='sens_method', default='central', choices=['central','forward','backward','GRIPP_R_METHOD','gripp_r_method'],
                       help='Método de diferenças finitas para o Jacobiano (dy/dθ)')
    parser.add_argument(
        '--sens-scale',
        dest='sens_scale',
        default='jacobian',
        choices=['jacobian', 'raw', 'range', 'dimensionless'],
        help=(
            "Matriz a salvar em 'coeficientes_sensibilidade.txt': "
            "jacobian (dy/dθ), range (Δy/(max-min)), dimensionless ((θ/y)·dy/dθ). "
            "'raw' é alias de 'jacobian'."
        ),
    )
    
    # Parâmetros específicos por modo
    parser.add_argument('--true-vals', nargs='+', help='Valores verdadeiros (para dados sintéticos)')
    parser.add_argument('--sigma', type=float, default=0.02, help='Desvio do ruído (para dados sintéticos)')
    parser.add_argument('--solver', default='L-BFGS-B', 
                       choices=['L-BFGS-B', 'Dual Annealing', 'CMA-ES', 'Differential Evolution', 'Luus-Jaakola'],
                       help='Método de otimização (para problema inverso)')
    parser.add_argument('--solver-config', help='Configuração do solver (JSON)')
    
    args = parser.parse_args()

    if args.setup_examples:
        setup_examples()
        return # Finaliza após configurar
    
    if not args.mode:
        parser.error("O argumento --mode é obrigatório, a menos que --setup-examples seja usado.")
    
    # Validação de argumentos obrigatórios
    if not args.config:
        if not args.n_params:
            parser.error("--n-params é obrigatório quando não se usa --config")
        if len(args.files) != args.n_params:
            parser.error("Número de arquivos deve ser igual ao número de parâmetros")
        if not args.command:
            parser.error("--command é obrigatório (ex: 'python direct_model.py')")
        
        config, param_list = create_config_from_args(args)
        init_vals = [float(x) for x in args.init_vals]
    else:
        parser.error("Carregamento de configuração JSON não implementado nesta versão CLI")
    
    # Executa operação solicitada
    try:
        if args.mode == 'synthetic':
            if not args.true_vals:
                parser.error("--true-vals é obrigatório para modo 'synthetic'")
            true_vals = [float(x) for x in args.true_vals]
            run_synthetic(config, true_vals, args.sigma)
        
        elif args.mode == 'cost':
            run_cost(config, init_vals)
        
        elif args.mode == 'sensitivity':
            run_sensitivity(config, init_vals)
        
        elif args.mode == 'inverse':
            solver_config = {}
            if args.solver_config:
                solver_config = json.loads(args.solver_config)
            run_inverse_problem(config, init_vals, args.solver, solver_config)

    finally:
        restore_originals(config)

if __name__ == "__main__":
    main()