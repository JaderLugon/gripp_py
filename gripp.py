# -*- coding: utf-8 -*-
# gripp.py
# Interface gráfica principal do gripp_py - General Inverse Problem Platform (Python)
# Baseado no pacote R GRIPP por Jader Lugon Junior e Antônio José Silva Neto

import FreeSimpleGUI as sg
import os
import numpy as np
import json

from config import GRIPPConfig
from read_write import change_parm
from cost import cost
from sensitivity import sensitivity
from synthetic import synthetic
from luus_jaakola import luus_jaakola

_has_configured_problem = False
sg.theme('LightBlue2')

def about_window():
    about_text = """
GRIPP - General Inverse Problem Platform
========================================

Versão: 1.0 (Python)
Baseado no pacote GRIPP original desenvolvido na linguagem R.
gripp_py - General Inverse Problem Platform
==========================================

Autores: Jader Lugon Junior,
         Nikolas Gomes Silveira de Souza,
         Rogério Atem de Carvalho,
         Antônio José Silva Neto

Data: 19/01/2026

Versão: 1.0 (Python)
Baseado no pacote R original de Jader Lugon Junior e Antônio José Silva Neto.
Foi aperfeiçoada para ampliar a funcionalidade original oferecendo múltiplos
métodos avançados para solução de problemas inversos.

Funcionalidades:
- Resolução de problemas inversos com múltiplos solvers
- Geração de dados sintéticos com ruído controlado
- Cálculo dos coeficientes de sensibilidade
- Suporte a modelos diretos externos (qualquer linguagem)
- Seleção de parâmetros a estimar (checkboxes)

Solvers disponíveis:
• L-BFGS-B, Dual Annealing, Levenberg-Marquardt
• Luus-Jaakola, CMA-ES, Differential Evolution, PSO

Como usar:
1. Defina o número de parâmetros
2. Marque quais parâmetros deseja estimar
3. Configure cada parâmetro em sua janela dedicada
4. Escolha o solver e execute a operação desejada
5. Salve/Carregue configurações para reprodutibilidade

Desenvolvido para pesquisa científica e ensino.
    """
    sg.popup_scrolled(about_text, title="Sobre o gripp_py", size=(80, 20))

def parameter_window(index, total, data):
    """Janela individual para configurar um parâmetro."""
    mode_options = ["Palavra-chave", "Número da linha"]
    current_mode = data.get("mode", "Palavra-chave")
    is_vector = data.get("is_vector", False)
    
    layout = [
        [sg.Text(f"⚙️ Parâmetro {index + 1} de {total}", font=("Helvetica", 12, "bold"))],
        [sg.Checkbox("Estimar este parâmetro", default=data.get("estimate", True), key="-ESTIMATE-")],
        
        [sg.Text("Modo de atribuição:"), 
         sg.Combo(mode_options, default_value=current_mode, key="-MODE-", enable_events=True)],
        
        [sg.Checkbox("É um vetor?", default=is_vector, key="-IS_VECTOR-", enable_events=True)],
        
        [sg.Text("Arquivo de entrada:"), sg.Input(data["file"], key="-FILE-", size=(25,1)),
         sg.FileBrowse(file_types=(("Text Files", "*.txt"),))],
        
        # Campos para Palavra-chave
        [sg.Text("Nome do parâmetro:"), sg.Input(data["name"], key="-NAME-", size=(15,1))],
        [sg.Text("Separador de atribuição:"), sg.Input(data.get("assign_separator", " = "), key="-ASSIGN_SEP-", size=(10,1))],
        
        # Campos para Número da linha
        [sg.Text("Linha (1-based):"), sg.Input(str(data.get("line", 1)), key="-LINE-", size=(10,1))],
        
        # Campos para Vetor (aparecem quando "É um vetor?" está marcado)
        [sg.Text("Separador de vetor:"), sg.Input(data.get("vector_separator", ";"), key="-VECTOR_SEP-", size=(10,1))],
        [sg.Text("Índice do elemento (1-based):"), sg.Input(str(data.get("vector_index", 1)), key="-VECTOR_INDEX-", size=(10,1))],
        
        [sg.Text("Valor inicial:"), sg.Input(str(data["init"]), key="-INIT-", size=(10,1))],
        [sg.Text("Limite mínimo:"), sg.Input(str(data["min"]), key="-MIN-", size=(10,1))],
        [sg.Text("Limite máximo:"), sg.Input(str(data["max"]), key="-MAX-", size=(10,1))],
        
        [sg.HSeparator()],
        [
            sg.Button("⬅ Anterior", disabled=(index == 0)),
            sg.Button("Próximo ➡", disabled=(index == total - 1)),
            sg.Button("Concluir", visible=(index == total - 1))
        ]
    ]
    
    window = sg.Window(f"Parâmetro {index + 1}", layout, finalize=True, modal=True)
    update_parameter_fields(window, current_mode, is_vector)
    return window
 
def update_parameter_fields(window, mode, is_vector):
    """Mostra/esconde campos com base no modo e tipo de dado."""
    # Modo de atribuição
    window["-NAME-"].update(visible=(mode == "Palavra-chave"))
    window["-ASSIGN_SEP-"].update(visible=(mode == "Palavra-chave"))
    window["-LINE-"].update(visible=(mode == "Número da linha"))
    
    # Campos de vetor
    window["-VECTOR_SEP-"].update(visible=is_vector)
    window["-VECTOR_INDEX-"].update(visible=is_vector)



def collect_parameters(n_params, initial_data=None):
    if initial_data is None:
        params = [
            {
                "file": "input.txt", "name": f"p{i+1}", "init": 0.0, "min": 0.0, "max": 1.0,
                "estimate": True, "mode": "Palavra-chave", "line": 1, 
                "is_vector": False, "assign_separator": " = ", "vector_separator": ";", "vector_index": 1
            }
            for i in range(n_params)
        ]
    else:
        params = initial_data

    i = 0
    while 0 <= i < n_params:
        win = parameter_window(i, n_params, params[i])
        
        while True:
            event, values = win.read()
            
            if event == sg.WIN_CLOSED:
                win.close()
                return None
                
            elif event in ["-MODE-", "-IS_VECTOR-"]:
                update_parameter_fields(win, values["-MODE-"], values["-IS_VECTOR-"])
                
            elif event in ["Próximo ➡", "⬅ Anterior", "Concluir"]:
                try:
                    mode = values["-MODE-"]
                    is_vector = values["-IS_VECTOR-"]
                    
                    param_data = {
                        "file": values["-FILE-"],
                        "init": float(values["-INIT-"]),
                        "min": float(values["-MIN-"]),
                        "max": float(values["-MAX-"]),
                        "estimate": values["-ESTIMATE-"],
                        "mode": mode,
                        "is_vector": is_vector,
                        "assign_separator": values["-ASSIGN_SEP-"] if mode == "Palavra-chave" else " = ",
                        "vector_separator": values["-VECTOR_SEP-"] if is_vector else ";",
                        "vector_index": int(values["-VECTOR_INDEX-"]) if is_vector else 1
                    }
                    
                    if mode == "Palavra-chave":
                        param_data["name"] = values["-NAME-"].strip()
                    else:  # Número da linha
                        param_data["name"] = f"linha_{values['-LINE-']}"
                        param_data["line"] = int(values["-LINE-"])
                        
                except (ValueError, KeyError) as e:
                    sg.popup_error("❌ Valores numéricos inválidos!")
                    continue
                
                params[i] = param_data
                win.close()
                
                if event == "Próximo ➡":
                    i += 1
                elif event == "⬅ Anterior":
                    i -= 1
                elif event == "Concluir":
                    i = n_params
                break
    
    return params


def parse_solver_config(config_str):
    if not config_str.strip():
        return {}
    try:
        return json.loads(config_str)
    except json.JSONDecodeError:
        try:
            result = eval(config_str, {"__builtins__": {}}, {})
            if isinstance(result, dict):
                return result
            else:
                raise ValueError("Configuração deve ser um dicionário")
        except Exception as e:
            raise ValueError(f"Formato inválido: {str(e)}")

def save_session(session_state, filename="gripp_config.json"):
    with open(filename, 'w') as f:
        json.dump(session_state, f, indent=2)
    return filename

def load_session(filename="gripp_config.json"):
    with open(filename, 'r') as f:
        return json.load(f)

def main_window(params, n_params, saved_values=None):
    if saved_values is None:
        saved_values = {
            "-COMMAND-": "python direct_model.py",
            "-RESULT-": "result.dat",
            "-TARGET-": "alvo.txt",
            "-SIGMA-": "2.0",
            "-PPDIF-": "1.0",
            "-TRUE_PARMS-": ",".join(["1.0"] * n_params),
            "-SOLVER-": "L-BFGS-B",
            "-SOLVER_CONFIG-": ""
        }
    
    layout = [
        [sg.Text("🧮 Configuração Geral", font=("Helvetica", 12, "bold"))],
        [sg.Text("Comando do modelo direto:"), sg.Input(saved_values["-COMMAND-"], key="-COMMAND-", size=(30,1))],
        [sg.Text("Arquivo de resultado:"), sg.Input(saved_values["-RESULT-"], key="-RESULT-", size=(20,1))],
        [sg.Text("Arquivo alvo (observado):"), sg.Input(saved_values["-TARGET-"], key="-TARGET-", size=(20,1))],
        [sg.Text("Desvio do ruído (%):"), sg.Input(saved_values["-SIGMA-"], size=(10,1), key="-SIGMA-"),
         sg.Text("Perturbação sensibilidade (%):"), sg.Input(saved_values["-PPDIF-"], size=(10,1), key="-PPDIF-")],
        [sg.Text("Parâmetros verdadeiros (para sintéticos):"), 
         sg.Input(saved_values["-TRUE_PARMS-"], key="-TRUE_PARMS-", size=(50,1))],
        [sg.Text("Método de otimização:"), 
         sg.Combo([
             "L-BFGS-B", "Dual Annealing", "Levenberg-Marquardt",
             "Luus-Jaakola", "CMA-ES", "Differential Evolution", "PSO (pyswarm)"
         ], default_value=saved_values["-SOLVER-"], key="-SOLVER-", size=(25,1))],
        [sg.Text("Configuração do solver (JSON ou dict):"), 
         sg.Input(saved_values["-SOLVER_CONFIG-"], key="-SOLVER_CONFIG-", size=(50,1))],
        [sg.HSeparator()],
        [sg.Button("🎯 Gerar Dados Sintéticos"), sg.Button("📉 Calcular Custo"),
         sg.Button("📊 Coeficientes de Sensibilidade"), sg.Button("🔍 Resolver Problema Inverso")],
        [sg.HSeparator()],
        [sg.Button("💾 Salvar Configuração"), sg.Button("📂 Carregar Configuração"),
         sg.Button("🏠 Voltar ao Início", key="🏠 Voltar ao Início"),
         sg.Button("ℹ️ Sobre o programa", key="ℹ️ Sobre o programa"),
         sg.Button("Sair", key="Sair")],
        [sg.Multiline(size=(85, 15), key="-OUTPUT-", font=("Consolas", 10), write_only=True, autoscroll=True)]
    ]
    return sg.Window("gripp_py - Problema Inverso", layout, finalize=True)


def handle_operation(event, values, param_list, n, window):
    try:
        # Separa parâmetros estimáveis dos fixos
        estimate_params = [p for p in param_list if p.get("estimate", True)]
        fixed_params = [p for p in param_list if not p.get("estimate", True)]
        
        if len(estimate_params) == 0 and event == "🔍 Resolver Problema Inverso":
            window["-OUTPUT-"].print("❌ Nenhum parâmetro selecionado para estimação!")
            return
            
        # Cria configuração do GRIPP
        config = GRIPPConfig()
        config.file_name = [p["file"] for p in param_list]
        config.folder_name = ["wd"] * n

        config.parm_name = []
        config.line_number = []
        config.parm_type = []      # 1 = palavra-chave, 2 = linha
        config.is_vector = []
        config.attrib_str = []     # separadores de atribuição
        config.vector_sep = []     # separadores de vetor  
        config.parm_vector = []    # índices vetoriais
        config.parm_min = [p["min"] for p in param_list]
        config.parm_max = [p["max"] for p in param_list]
        config.command = values["-COMMAND-"]
        config.result = values["-RESULT-"]
        config.target = values["-TARGET-"]
        config.ppdif = float(values["-PPDIF-"])

        # Cria configuração do GRIPP
        config = GRIPPConfig()
        config.file_name = [p["file"] for p in param_list]
        config.folder_name = ["wd"] * n
        config.parm_name = []
        config.line_number = []
        config.parm_type = []      # 1 = palavra-chave, 2 = linha
        config.is_vector = []
        config.attrib_str = []     # separadores de atribuição
        config.vector_sep = []     # separadores de vetor  
        config.parm_vector = []    # índices vetoriais
        config.parm_min = [p["min"] for p in param_list]
        config.parm_max = [p["max"] for p in param_list]
        config.command = values["-COMMAND-"]
        config.result = values["-RESULT-"]
        config.target = values["-TARGET-"]
        config.ppdif = float(values["-PPDIF-"])

        for p in param_list:
            config.parm_name.append(p["name"])
            config.line_number.append(p.get("line", 1))
            config.parm_type.append(1 if p["mode"] == "Palavra-chave" else 2)
            config.is_vector.append(p.get("is_vector", False))
            config.attrib_str.append(p.get("assign_separator", " = "))
            config.vector_sep.append(p.get("vector_separator", ";"))
            config.parm_vector.append(p.get("vector_index", 1))
            
            # Define o separador/atribuição correto
            if p["mode"] == "Vetor com separador":
                config.attrib_str.append(p.get("separator", ";"))
            else:
                config.attrib_str.append(" = ")

        config.parm_min = [p["min"] for p in param_list]
        config.parm_max = [p["max"] for p in param_list]
        config.command = values["-COMMAND-"]
        config.result = values["-RESULT-"]
        config.target = values["-TARGET-"]
        config.ppdif = float(values["-PPDIF-"])

        # Valores iniciais de TODOS os parâmetros
        all_init_vals = [p["init"] for p in param_list]
        # Valores iniciais APENAS dos parâmetros a estimar
        estimate_init_vals = [p["init"] for p in estimate_params]
        estimate_min_vals = [p["min"] for p in estimate_params]
        estimate_max_vals = [p["max"] for p in estimate_params]

        try:
            if event == "🎯 Gerar Dados Sintéticos":
                true_vals = [float(x) for x in values["-TRUE_PARMS-"].split(",")]
                if len(true_vals) != n:
                    window["-OUTPUT-"].print(f"❌ Forneça exatamente {n} parâmetros verdadeiros.")
                    return
                sigma = float(values["-SIGMA-"]) / 100.0
                synth = synthetic(config, true_vals, sigma)
                np.savetxt("alvo_sintetico.txt", synth, fmt="%.6f")
                window["-OUTPUT-"].print("✅ Dados sintéticos salvos em 'alvo_sintetico.txt'")
                window["-OUTPUT-"].print("📊 Dados sintéticos:")
                for i, val in enumerate(synth[:10]):
                    window["-OUTPUT-"].print(f"   [{i+1:2d}] {val:.6f}")
                if len(synth) > 10:
                    window["-OUTPUT-"].print(f"   ... (+{len(synth)-10} valores)")

            elif event == "📉 Calcular Custo":
                # Usa todos os parâmetros atuais
                c = cost(all_init_vals, config)
                window["-OUTPUT-"].print("📉 FUNÇÃO DE CUSTO")
                window["-OUTPUT-"].print(f"   Valor: {c:.6e}")
                window["-OUTPUT-"].print(f"   Parâmetros usados: {all_init_vals}")

            elif event == "📊 Coeficientes de Sensibilidade":
                # Calcula sensibilidade apenas para parâmetros estimáveis
                S = sensitivity(config, all_init_vals)
                # Filtra colunas correspondentes aos parâmetros estimáveis
                estimate_indices = [i for i, p in enumerate(param_list) if p.get("estimate", True)]
                if estimate_indices:
                    S_filtered = S[:, estimate_indices]
                    norms = np.linalg.norm(S_filtered, axis=0)
                    window["-OUTPUT-"].print("📊 COEFICIENTES DE SENSIBILIDADE")
                    window["-OUTPUT-"].print(f"   Dimensões: {S.shape[0]} observações × {len(estimate_indices)} parâmetros estimáveis")
                    window["-OUTPUT-"].print("   Normas das colunas (importância relativa):")
                    for i, idx in enumerate(estimate_indices):
                        name = param_list[idx]["name"]
                        window["-OUTPUT-"].print(f"   ‖∂f/∂{name}‖ = {norms[i]:.6e}")
                    window["-OUTPUT-"].print("   Coeficientes Modificados de Sensibilidade:")
                    for i, idx in enumerate(estimate_indices):
                        name = param_list[idx]["name"]
                        window["-OUTPUT-"].print(f"   {name}.‖∂f/∂{name}‖ = {all_init_vals[i]*norms[i]:.6e}")
                else:
                    window["-OUTPUT-"].print("📊 COEFICIENTES DE SENSIBILIDADE")
                    window["-OUTPUT-"].print("   Nenhum parâmetro marcado para estimação.")

            elif event == "🔍 Resolver Problema Inverso":
                solver = values["-SOLVER-"]
                window["-OUTPUT-"].print("🔍 RESOLVENDO PROBLEMA INVERSO")
                window["-OUTPUT-"].print(f"   Método: {solver}")
                window["-OUTPUT-"].print(f"   Parâmetros a estimar: {[p['name'] for p in estimate_params]}")
                if fixed_params:
                    window["-OUTPUT-"].print(f"   Parâmetros fixos: {[p['name'] for p in fixed_params]}")

                # Função wrapper que combina parâmetros estimáveis com fixos
                def cost_wrapper(estimate_vals):
                    # Reconstrói vetor completo de parâmetros
                    full_vals = []
                    estimate_idx = 0
                    for p in param_list:
                        if p.get("estimate", True):
                            full_vals.append(estimate_vals[estimate_idx])
                            estimate_idx += 1
                        else:
                            full_vals.append(p["init"])  # valor fixo
                    return cost(full_vals, config)

                try:
                    solver_config = parse_solver_config(values["-SOLVER_CONFIG-"])
                except ValueError as e:
                    window["-OUTPUT-"].print(f"⚠️ Configuração do solver ignorada: {str(e)}")
                    solver_config = {}

                if solver == "CMA-ES":
                    import cma
                    opts = cma.CMAOptions()
                    opts['bounds'] = [estimate_min_vals, estimate_max_vals]
                    opts['maxfevals'] = solver_config.get('maxfevals', 300)
                    es = cma.CMAEvolutionStrategy(estimate_init_vals, 0.3, opts)
                    while not es.stop():
                        X = es.ask()
                        fit = [cost_wrapper(x.tolist()) for x in X]
                        es.tell(X, fit)
                    estimate_res = {'x': es.result.xbest, 'fun': es.result.fbest}

                elif solver == "Differential Evolution":
                    from scipy.optimize import differential_evolution
                    de_config = {
                        'maxiter': solver_config.get('maxiter', 100),
                        'popsize': solver_config.get('popsize', 15),
                        'seed': 42
                    }
                    result_obj = differential_evolution(
                        cost_wrapper,
                        bounds=list(zip(estimate_min_vals, estimate_max_vals)),
                        **de_config
                    )
                    estimate_res = {'x': result_obj.x, 'fun': result_obj.fun}

                elif solver == "PSO (pyswarm)":
                    try:
                        from pyswarm import pso
                        lb, ub = estimate_min_vals, estimate_max_vals
                        pso_config = {
                            'swarmsize': solver_config.get('swarmsize', 30),
                            'maxiter': solver_config.get('maxiter', 100)
                        }
                        xopt, fopt = pso(cost_wrapper, lb, ub, **pso_config)
                        estimate_res = {'x': xopt, 'fun': fopt}
                    except ImportError:
                        window["-OUTPUT-"].print("❌ Pacote 'pyswarm' não instalado. Execute: pip install pyswarm")
                        return

                elif solver == "Luus-Jaakola":
                    lj_config = {
                        'max_iter': solver_config.get('max_iter', 500),
                        'reduction_factor': solver_config.get('reduction_factor', 0.95),
                        'seed': 42
                    }
                    estimate_res = luus_jaakola(cost_wrapper,
                                               bounds=list(zip(estimate_min_vals, estimate_max_vals)),
                                               x0=estimate_init_vals, **lj_config)

                elif solver == "Dual Annealing":
                    from scipy.optimize import dual_annealing
                    da_config = {
                        'maxiter': solver_config.get('maxiter', 200),
                        'seed': 42
                    }
                    res_obj = dual_annealing(cost_wrapper,
                                             bounds=list(zip(estimate_min_vals, estimate_max_vals)),
                                             x0=estimate_init_vals, **da_config)
                    estimate_res = {'x': res_obj.x, 'fun': res_obj.fun}

                elif solver == "Levenberg-Marquardt":
                    from scipy.optimize import least_squares
                    from residuals import residuals
                    
                    def residuals_wrapper(estimate_vals):
                        full_vals = []
                        estimate_idx = 0
                        for p in param_list:
                            if p.get("estimate", True):
                                full_vals.append(estimate_vals[estimate_idx])
                                estimate_idx += 1
                            else:
                                full_vals.append(p["init"])
                        return residuals(full_vals, config)
                    
                    lm_config = {
                        'max_nfev': solver_config.get('max_nfev', 200)
                    }
                    res_obj = least_squares(residuals_wrapper, estimate_init_vals, method='lm', **lm_config)
                    estimate_res = {'x': res_obj.x, 'fun': np.sum(res_obj.fun**2)}

                else:  # L-BFGS-B
                    from scipy.optimize import minimize
                    lbfgs_config = {
                        'maxiter': solver_config.get('maxiter', 100)
                    }
                    res_obj = minimize(cost_wrapper, x0=estimate_init_vals,
                                       bounds=list(zip(estimate_min_vals, estimate_max_vals)),
                                       method='L-BFGS-B', options=lbfgs_config)
                    estimate_res = {'x': res_obj.x, 'fun': res_obj.fun}

                # Reconstrói solução completa
                full_solution = []
                estimate_idx = 0
                for p in param_list:
                    if p.get("estimate", True):
                        full_solution.append(estimate_res['x'][estimate_idx])
                        estimate_idx += 1
                    else:
                        full_solution.append(p["init"])  # mantém valor fixo

                window["-OUTPUT-"].print("✅ SOLUÇÃO DO PROBLEMA INVERSO")
                for i, p in enumerate(param_list):
                    status = " (estimado)" if p.get("estimate", True) else " (fixo)"
                    window["-OUTPUT-"].print(f"   {p['name']}: {full_solution[i]:.6f}{status}")
                window["-OUTPUT-"].print(f"   Custo final: {estimate_res['fun']:.6e}")
                initial_cost = cost(all_init_vals, config)
                if initial_cost > 0:
                    improvement = 100 * (1 - estimate_res['fun'] / initial_cost)
                    window["-OUTPUT-"].print(f"   Melhoria: {improvement:.2f}%")

        except Exception as e:
            window["-OUTPUT-"].print(f"❌ Erro na entrada dos parâmetros: {str(e)}")
            return

    except Exception as e:
        window["-OUTPUT-"].print(f"❌ Erro durante execução: {str(e)}")


def create_default_session():
    return {
        'param_list': None,
        'main_values': {
            "-COMMAND-": "python direct_model.py",
            "-RESULT-": "result.dat",
            "-TARGET-": "alvo.txt",
            "-SIGMA-": "2.0",
            "-PPDIF-": "1.0",
            "-TRUE_PARMS-": "",
            "-SOLVER-": "L-BFGS-B",
            "-SOLVER_CONFIG-": ""
        },
        'n_params': 3
    }

# Adicione esta variável global no início do arquivo, após os imports
_has_configured_problem = False


def run():
    """Função principal que pode ser chamada recursivamente para 'voltar ao início'."""
    global _has_configured_problem
    
    # --- Tela inicial: Carregar ou começar novo? ---
    layout_start = [
        [sg.Text("🧮 Bem-vindo ao gripp_py!", font=("Helvetica", 12, "bold"))],
        [sg.Text("Deseja carregar uma configuração existente?")],
        [sg.Button("📂 Carregar Configuração"),
         sg.Button("🆕 Novo Problema"),
         sg.Button("ℹ️ Sobre o programa")]
    ]
    
    # Adiciona botão "Editar problema atual" se o usuário já configurou um problema
    if _has_configured_problem:
        layout_start.insert(2, [sg.Button("✏️ Editar problema atual")])
    
    win_start = sg.Window("gripp_py - Início", layout_start)
    
    session_state = None
    
    while True:
        event, _ = win_start.read()
        
        if event == sg.WIN_CLOSED:
            win_start.close()
            return
            
        elif event == "📂 Carregar Configuração":
            filename = sg.popup_get_file("Selecione arquivo de configuração", file_types=(("JSON Files", "*.json"),))
            if filename:
                try:
                    session_state = load_session(filename)
                    _has_configured_problem = True  # Marca que temos configuração
                    win_start.close()
                    break
                except Exception as e:
                    sg.popup_error(f"Erro ao carregar: {str(e)}")
        
        elif event == "✏️ Editar problema atual":
            # Cria uma sessão vazia para permitir edição
            session_state = create_default_session()
            _has_configured_problem = True
            win_start.close()
            break
                
        elif event == "ℹ️ Sobre o programa":
            about_window()
            
        elif event == "🆕 Novo Problema":
            session_state = create_default_session()
            _has_configured_problem = True  # Marca que vamos configurar um problema
            win_start.close()
            break

    if session_state is None:
        return

    # --- Agora continua com a sessão definida ---
    while True:
        layout0 = [[sg.Text("🔢 Quantos parâmetros deseja estimar?")],
                   [sg.Input(str(session_state['n_params']), size=(10,1), key="-N-")],
                   [sg.Button("Continuar Configuração")]]
        win0 = sg.Window("Número de Parâmetros", layout0)
        event, values = win0.read()
        if event == sg.WIN_CLOSED:
            win0.close()
            return
        session_state['n_params'] = int(values["-N-"])
        win0.close()

        session_state['param_list'] = collect_parameters(
            session_state['n_params'], 
            session_state['param_list']
        )
        if session_state['param_list'] is None:
            return

        window = main_window(session_state['param_list'], session_state['n_params'], session_state['main_values'])
        
        while True:
            event, values = window.read()
            
            if event == sg.WIN_CLOSED or event == "Sair":
                window.close()
                return
                
            elif event == "🏠 Voltar ao Início":
                window.close()
                run()  # ← VOLTA AO INÍCIO!
                return
                
            elif event == "💾 Salvar Configuração":
                try:
                    filename = sg.popup_get_text("Nome do arquivo:", default_text="gripp_config.json")
                    if filename:
                        if not filename.endswith('.json'):
                            filename += '.json'
                        save_session(session_state, filename)
                        window["-OUTPUT-"].print(f"✅ Configuração salva em: {filename}")
                except Exception as e:
                    window["-OUTPUT-"].print(f"❌ Erro ao salvar: {str(e)}")
                    
            elif event == "📂 Carregar Configuração":
                try:
                    filename = sg.popup_get_file("Carregar configuração", file_types=(("JSON Files", "*.json"),))
                    if filename:
                        session_state = load_session(filename)
                        _has_configured_problem = True
                        window.close()
                        break
                except Exception as e:
                    window["-OUTPUT-"].print(f"❌ Erro ao carregar: {str(e)}")
                    
            elif event == "ℹ️ Sobre o programa":
                about_window()
                    
            else:
                session_state['main_values'].update({k: values[k] for k in session_state['main_values'].keys()})
                handle_operation(event, values, session_state['param_list'], session_state['n_params'], window)

if __name__ == "__main__":
    run()