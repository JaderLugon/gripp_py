#!/usr/bin/env python3
# gripp_cli.py
# Interface de linha de comando para gripp_py
# Permite executar todas as rotinas sem GUI

import argparse
import json
import numpy as np
from config import GRIPPConfig
from read_write import change_parm
from cost import cost
from sensitivity import sensitivity
from synthetic import synthetic
from luus_jaakola import luus_jaakola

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
    """Calcula coeficientes de sensibilidade e salva resultado."""
    print("Calculando coeficientes de sensibilidade...")
    S = sensitivity(config, init_vals)
    norms = np.linalg.norm(S, axis=0)
    
    # Salva em arquivo
    with open("coeficientes_sensibilidade.txt", "w") as f:
        f.write("COEFICIENTES DE SENSIBILIDADE\n")
        f.write(f"Dimensões: {S.shape[0]} observações × {S.shape[1]} parâmetros\n")
        f.write("Normas das colunas (importância relativa):\n")
        for i, name in enumerate(config.parm_name):
            f.write(f"df/d{name} = {norms[i]:.6e}\n")
        f.write("Coeficientes Modificados de Sensibilidade:\n")
        for i, name in enumerate(config.parm_name):
            modified = init_vals[i] * norms[i]
            f.write(f"{name}.df/d{name} = {modified:.6e}\n")
    
    print("COEFICIENTES DE SENSIBILIDADE")
    print(f"   Dimensões: {S.shape[0]} observações × {S.shape[1]} parâmetros")
    print("   Normas das colunas (importância relativa):")
    for i, name in enumerate(config.parm_name):
        print(f"   df/d{name} = {norms[i]:.6e}")
    print("   Coeficientes Modificados de Sensibilidade:")
    for i, name in enumerate(config.parm_name):
        modified = init_vals[i] * norms[i]
        print(f"   {name}.df/d{name} = {modified:.6e}")
    print("Resultado salvo em: coeficientes_sensibilidade.txt")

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

def main():
    parser = argparse.ArgumentParser(
        description='gripp_py - Plataforma para Problemas Inversos (CLI)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:

1. Gerar dados sintéticos:
   python gripp_cli.py --mode synthetic \\
       --n-params 3 \\
       --files input.txt input.txt input.txt \\
       --names A B C \\
       --init-vals 0.5 1.0 40.0 \\
       --true-vals 1.0 3.0 50.0 \\
       --sigma 2.0 \\
       --command "python direct_model.py"

2. Calcular custo:
   python gripp_cli.py --mode cost \\
       --n-params 3 \\
       --files input.txt input.txt input.txt \\
       --names A B C \\
       --init-vals 0.5 1.0 40.0 \\
       --command "python direct_model.py"

3. Coeficientes de sensibilidade:
   python gripp_cli.py --mode sensitivity \\
       --n-params 3 \\
       --files input.txt input.txt input.txt \\
       --names A B C \\
       --init-vals 0.5 1.0 40.0 \\
       --command "python direct_model.py"

4. Resolver problema inverso:
   python gripp_cli.py --mode inverse \\
       --n-params 3 \\
       --files input.txt input.txt input.txt \\
       --names A B C \\
       --init-vals 0.5 1.0 40.0 \\
       --min-vals 0.0 0.0 0.0 \\
       --max-vals 2.0 5.0 100.0 \\
       --command "python direct_model.py" \\
       --solver "CMA-ES" \\
       --solver-config '{"maxfevals":500}'

5. Parâmetro vetorial (ex: coeficientes = 0.1, 7.0, 50.0):
   python gripp_cli.py --mode inverse \\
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
    
    # Modo de operação
    parser.add_argument('--mode', choices=['synthetic', 'cost', 'sensitivity', 'inverse'], 
                       required=True, help='Modo de operação')
    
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
    parser.add_argument('--command', default='python direct_model.py', help='Comando do modelo direto')
    parser.add_argument('--result', default='result.dat', help='Arquivo de resultado')
    parser.add_argument('--target', default='alvo.txt', help='Arquivo alvo')
    parser.add_argument('--ppdif', type=float, default=1.0, help='Perturbação para sensibilidade (%)')
    
    # Parâmetros específicos por modo
    parser.add_argument('--true-vals', nargs='+', help='Valores verdadeiros (para dados sintéticos)')
    parser.add_argument('--sigma', type=float, default=0.02, help='Desvio do ruído (para dados sintéticos)')
    parser.add_argument('--solver', default='L-BFGS-B', 
                       choices=['L-BFGS-B', 'Dual Annealing', 'CMA-ES', 'Differential Evolution', 'Luus-Jaakola'],
                       help='Método de otimização (para problema inverso)')
    parser.add_argument('--solver-config', help='Configuração do solver (JSON)')
    
    args = parser.parse_args()
    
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

if __name__ == "__main__":
    main()