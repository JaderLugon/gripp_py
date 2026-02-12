# -*- coding: utf-8 -*-
# gripp.py
# Interface gráfica principal do gripp_py - General Inverse Problem Platform (Python)
# Baseado no pacote R GRIPP por Jader Lugon Junior e Antônio José Silva Neto

import os
# Evita backends GUI do Matplotlib (trava em threads no Windows)
os.environ.setdefault('MPLBACKEND', 'Agg')
try:
    import matplotlib
    matplotlib.use('Agg', force=True)
except Exception:
    pass
import FreeSimpleGUI as sg
import numpy as np
import json
import ast
import datetime
import threading
import traceback
import subprocess

from .config import GRIPPConfig
from .read_write import change_parm, restore_originals
from .cost import cost
from .sensitivity import sensitivity, jacobian_y, gradient_cost, dimensionless_sensitivity, normalize_sensitivity_method
from .synthetic import synthetic
from .luus_jaakola import luus_jaakola

_has_configured_problem = False
sg.theme('LightBlue2')

def about_window():
    about_text = """
GRIPP - General Inverse Problem Platform
========================================

Versão: 1.1 (Python)
Baseado no pacote GRIPP original desenvolvido na linguagem R.
gripp_py - General Inverse Problem Platform
==========================================

Autores: Jader Lugon Junior,
         Nikolas Gomes Silveira de Souza,
         Rogério Atem de Carvalho,
         Antônio José Silva Neto

Data: 29/01/2026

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
            result = ast.literal_eval(config_str)
            if isinstance(result, dict):
                return result
            else:
                raise ValueError("Configuração deve ser um dicionário")
        except Exception as e:
            raise ValueError(f"Formato inválido: {str(e)}")


def _safe_abspath(path: str) -> str:
    try:
        return os.path.abspath(path)
    except Exception:
        return str(path)


def _build_math_section(event, values, param_list, solver, solver_config):
    """
    Retorna uma lista de linhas com as equações/definições usadas pelo GRIPP nesta operação.
    Objetivo: transparência para o usuário no 'plano de execução'.
    """
    def _to_float(x, default=None):
        try:
            return float(x)
        except Exception:
            return default

    lines = []
    # Símbolos comuns
    lines.append("Definições:")
    lines.append("  θ = vetor de parâmetros (na ordem configurada)")
    lines.append("  y(θ) = saída do modelo direto (vetor lido de RESULT)")
    lines.append("  y*   = vetor observado/alvo (vetor lido de TARGET, quando aplicável)")
    lines.append("")
    lines.append("Ligação com o código:")
    lines.append("  1) change_parm(config, θ) edita arquivos de entrada (com backup e restauração)")
    lines.append("  2) run_direct_model(config) executa o comando definido em 'Command'")
    lines.append("  3) read_result/read_target leem RESULT/TARGET como vetores numéricos")
    lines.append("")

    # Equações por operação
    if event in ("📉 Calcular Custo", "🔍 Resolver Problema Inverso"):
        lines.append("Função objetivo (custo) usada atualmente:")
        lines.append("  J(θ) = Σ_k ( y_k(θ) - y*_k )²     (SSE: soma dos erros quadráticos)")
        lines.append("  (no código: np.sum((result - target)**2))")
        lines.append("")
        lines.append("Resíduo (quando usado):")
        lines.append("  r(θ) = y* - y(θ)")
        lines.append("  (no código: residuals = target - result)")
        lines.append("")
        # Observações sobre o solver
        if event == "🔍 Resolver Problema Inverso":
            lines.append("Como o solver usa J(θ):")
            if solver == "Luus-Jaakola":
                mi = None
                try:
                    mi = int(solver_config.get("max_iter")) if isinstance(solver_config, dict) and solver_config.get("max_iter") is not None else None
                except Exception:
                    mi = None
                if mi is None:
                    lines.append("  Luus-Jaakola: total de avaliações do custo ≈ 1 + max_iter (padrão do GUI pode ser alto).")
                else:
                    lines.append(f"  Luus-Jaakola: total de avaliações do custo = 1 + max_iter = {mi+1}.")
                lines.append("  Regra: gera x_new perto do melhor atual e reduz a região por 'reduction_factor'.")
            elif solver == "Levenberg-Marquardt":
                lines.append("  Levenberg–Marquardt minimiza 1/2 · ||r(θ)||² (ajuste por mínimos quadrados).")
                lines.append("  Dica de limite: use {'max_nfev': N} para limitar avaliações.")
            elif solver in ("L-BFGS-B", "Dual Annealing", "Differential Evolution", "CMA-ES", "PSO (pyswarm)"):
                lines.append("  O solver chama J(θ) repetidamente; o total depende das opções (maxiter/popsize/maxfevals...).")
            lines.append("")

    if event == "📊 Coeficientes de Sensibilidade":
        ppdif = _to_float(values.get("-PPDIF-"), None)
        lines.append("Matriz de sensibilidade (implementação atual):")
        lines.append("  Para cada parâmetro i:")
        lines.append("    Δ_i = (PPDIF/100) · (max_i - min_i)")
        lines.append("    θ_i⁺ = min(θ_i + Δ_i, max_i)   |  θ_i⁻ = max(θ_i - Δ_i, min_i)")
        lines.append("    S_{k,i} = ( y_k(θ⁺) - y_k(θ⁻) ) / (max_i - min_i)")
        lines.append("  (obs.: é uma derivada aproximada normalizada pela faixa do parâmetro)")
        lines.append("")
        if ppdif is not None:
            lines.append(f"PPDIF configurado: {ppdif:.6g}%")
            lines.append("Δ_i por parâmetro (com base em min/max):")
            for p in param_list:
                try:
                    d = (ppdif/100.0) * (float(p.get("max")) - float(p.get("min")))
                    lines.append(f"  - {p.get('name','')}: Δ = {d:.6g}  (faixa = {float(p.get('max'))-float(p.get('min')):.6g})")
                except Exception:
                    lines.append(f"  - {p.get('name','')}: Δ = (não foi possível calcular)")
            lines.append("")
        lines.append("Métrica mostrada no CLI (importância relativa):")
        lines.append("  norma_i = || S[:, i] ||₂")
        lines.append("  sens_mod_i = θ_i · norma_i")
        lines.append("")

    if event == "🎯 Gerar Dados Sintéticos":
        sig_pct = _to_float(values.get("-SIGMA-"), None)
        lines.append("Geração de alvo sintético (implementação atual):")
        lines.append("  Primeiro: y_true = y(θ_true)")
        lines.append("  Depois:   y_syn = y_true · (1 + ε)")
        lines.append("            ε ~ Normal(0, σ)  (ruído relativo ponto a ponto)")
        if sig_pct is not None:
            lines.append(f"  σ = SIGMA/100 = {sig_pct/100.0:.6g}  (SIGMA informado: {sig_pct:.6g}%)")
        else:
            lines.append("  σ = SIGMA/100 (SIGMA é informado no GUI em %)")
        lines.append("")

    # Nota sobre edição de arquivos
    lines.append("Como os parâmetros são aplicados nos arquivos (resumo):")
    lines.append("  - Modo 'Palavra-chave': encontra a linha do tipo  NOME + separador  e troca o valor à direita.")
    lines.append("  - Modo 'Linha': altera diretamente a linha N (line_number).")
    lines.append("  - Se 'vetor' estiver ativo: o valor à direita é dividido pelo separador do vetor, e só o índice escolhido é trocado.")
    return lines

def _build_run_plan(event, values, param_list, estimate_params, fixed_params, solver, solver_config):
    lines = []
    lines.append("PLANO DE EXECUÇÃO (transparência de entrada)")
    lines.append("=" * 70)
    lines.append(f"Operação: {event}")
    if event == "🔍 Resolver Problema Inverso":
        lines.append(f"Solver: {solver}")
        lines.append(f"Solver config: {solver_config if solver_config else '(vazio -> defaults)'}")
        lines.append(f"Parâmetros a estimar: {[p['name'] for p in estimate_params]}")
        if fixed_params:
            lines.append(f"Parâmetros fixos: {[p['name'] for p in fixed_params]}")
    lines.append("")
    lines.append("O GRIPP irá executar nesta ordem:")
    if event == "🎯 Gerar Dados Sintéticos":
        steps = [
            "Preservar os arquivos originais de entrada (backup em memória)",
            "Aplicar os parâmetros verdadeiros nos arquivos de entrada",
            "Rodar o modelo direto (comando abaixo)",
            "Ler o resultado e gerar um alvo sintético com ruído (sigma)",
            "Restaurar os arquivos originais de entrada (sem perder nada)",
        ]
    elif event == "📊 Coeficientes de Sensibilidade":
        steps = [
            "Preservar os arquivos originais de entrada (backup em memória)",
            "Rodar o modelo várias vezes com pequenas perturbações (ppdif)",
            "Calcular a matriz de sensibilidade",
            "Restaurar os arquivos originais de entrada (sem perder nada)",
        ]
    elif event == "📉 Calcular Custo":
        steps = [
            "Preservar os arquivos originais de entrada (backup em memória)",
            "Aplicar os parâmetros nos arquivos de entrada",
            "Rodar o modelo direto (comando abaixo)",
            "Ler result vs alvo e calcular SSE (custo)",
            "Restaurar os arquivos originais de entrada (sem perder nada)",
        ]
    else:  # inverso
        steps = [
            "Preservar os arquivos originais de entrada (backup em memória)",
            "O solver chamará a função de custo repetidamente (muitas tentativas)",
            "A cada tentativa: aplica parâmetros -> roda modelo -> lê result -> calcula custo",
            "Ao final, mostra a melhor solução encontrada",
            "Restaurar os arquivos originais de entrada (sem perder nada)",
        ]
    for i, s in enumerate(steps, 1):
        lines.append(f"  {i}) {s}")
    lines.append("")
    lines.append("Comando do modelo direto:")
    lines.append(f"  {values.get('-COMMAND-', '').strip()}")
    lines.append("")
    lines.append("Arquivos principais:")
    lines.append(f"  Result (saída do modelo): {values.get('-RESULT-', '')}  -> {_safe_abspath(values.get('-RESULT-',''))}")
    lines.append(f"  Target (observado/alvo): {values.get('-TARGET-', '')}  -> {_safe_abspath(values.get('-TARGET-',''))}")
    lines.append("")
    lines.append("Parâmetros (entrada):")
    for i, p in enumerate(param_list):
        est = p.get("estimate", True)
        mode = p.get("mode", "")
        lines.append(f"{i+1:02d}) {p.get('name','')}  {'[ESTIMAR]' if est else '[FIXO]'}")
        lines.append(f"    arquivo: {p.get('file','')} -> {_safe_abspath(p.get('file',''))}")
        if mode == "Palavra-chave":
            lines.append(f"    modo: palavra-chave | sep: {repr(p.get('assign_separator',' = '))}")
        else:
            lines.append(f"    modo: número da linha | linha: {p.get('line',1)}")
        if p.get("is_vector", False):
            lines.append(f"    vetor: sim | sep: {repr(p.get('vector_separator',';'))} | idx: {p.get('vector_index',1)}")
        else:
            lines.append("    vetor: não")
        lines.append(f"    init/min/max: {p.get('init')} / {p.get('min')} / {p.get('max')}")
    lines.append("")
    lines.append("EQUAÇÕES / MODELO MATEMÁTICO (o que será calculado)")
    lines.append("-" * 70)
    lines.extend(_build_math_section(event, values, param_list, solver, solver_config))
    lines.append("")

    # Checagens rápidas
    warnings = []
    if not values.get("-COMMAND-", "").strip():
        warnings.append("Comando do modelo direto está vazio.")
    for p in param_list:
        f = p.get("file", "")
        if f and not os.path.exists(f):
            warnings.append(f"Arquivo de entrada não encontrado: {f}")
    target = values.get("-TARGET-", "")
    if target and (not os.path.exists(target)) and event in ("📉 Calcular Custo", "📊 Coeficientes de Sensibilidade", "🔍 Resolver Problema Inverso"):
        warnings.append(f"Arquivo alvo não encontrado (necessário para esta operação): {target}")

    if warnings:
        lines.append("ALERTAS / CHECAGENS:")
        for w in warnings:
            lines.append(f"  - ⚠️ {w}")
        lines.append("")
        if event == "🔍 Resolver Problema Inverso" and not solver_config:
            lines.append("Sugestão (para não 'rodar solto'): defina limites no Solver config. Exemplos:")
            lines.append('  Luus-Jaakola: {"max_iter": 30, "reduction_factor": 0.95, "seed": 1}')
            lines.append('  L-BFGS-B: {"maxiter": 20}')
            lines.append('  Levenberg-Marquardt: {"max_nfev": 80}')
            lines.append("")
    return "\n".join(lines)


def _split_plan_math(plan_text: str):
    """Separa o texto do plano e a seção de equações para exibir em abas."""
    marker = "EQUAÇÕES / MODELO MATEMÁTICO (o que será calculado)"
    plan_only = plan_text
    math_text = ""
    if marker in plan_text:
        before, after = plan_text.split(marker, 1)
        plan_only = before.rstrip()
        math_text = (marker + after).strip()
    if not math_text:
        math_text = "Nenhuma equação foi gerada para esta operação."
    return plan_only, math_text


def confirm_execution_window(plan_text: str):
    # Separa a seção matemática para ficar bem visível em uma aba própria
    plan_only, math_text = _split_plan_math(plan_text)

    layout = [
        [sg.Text("✅ Conferência antes de executar", font=("Helvetica", 12, "bold"))],
        [sg.Text("Revise a entrada. Você pode cancelar se algo estiver errado.")],
        [sg.TabGroup([[
            sg.Tab("Plano", [[sg.Multiline(plan_only, size=(105, 22), font=("Consolas", 9), disabled=True)]], expand_x=True, expand_y=True),
            sg.Tab("Equações", [[sg.Multiline(math_text, size=(105, 22), font=("Consolas", 9), disabled=True)]], expand_x=True, expand_y=True),
        ]], expand_x=True, expand_y=True)],
        [sg.Checkbox("Mostrar DEBUG no CMD/terminal (imprime avaliações e saída do modelo)", default=False, key="-DBG-")],
        [sg.Checkbox("Gerar relatório de execução (run_report_*.txt)", default=True, key="-REPORT-")],
        [sg.Button("Executar", key="-RUN-"), sg.Button("Cancelar", key="-CANCEL-")],
    ]
    win = sg.Window("Conferência de Entrada", layout, modal=True, finalize=True, resizable=True)
    while True:
        ev, vals = win.read()
        if ev in (sg.WIN_CLOSED, "-CANCEL-"):
            win.close()
            return False, False, False
        if ev == "-RUN-":
            dbg = bool(vals.get("-DBG-", False))
            rep = bool(vals.get("-REPORT-", True))
            win.close()
            return True, dbg, rep


def plot_viewer_window(plot_paths: list[str], title: str = "Plots da execução"):
    """Abre uma janela GUI para navegar entre arquivos PNG gerados.

    Ajuste proporcional:
      - Por padrão, a imagem é redimensionada (mantendo a proporção) para caber na área útil da janela.
      - Se Pillow (PIL) não estiver instalado, cai no modo antigo (sem redimensionar).
      - Botão "Ajustar" recalcula o tamanho usando o tamanho atual da janela.
    """
    plot_paths = [os.path.abspath(p) for p in (plot_paths or []) if isinstance(p, str) and os.path.exists(p)]
    if not plot_paths:
        sg.popup("Nenhum plot encontrado para abrir.", title="Plots", keep_on_top=True)
        return

    idx = 0

    # Import opcional para redimensionamento
    try:
        from PIL import Image  # type: ignore
        _HAS_PIL = True
    except Exception:
        Image = None  # type: ignore
        _HAS_PIL = False

    def _safe_basename(p: str) -> str:
        try:
            return os.path.basename(p)
        except Exception:
            return str(p)

    def _compute_fit_area(win_size: tuple[int, int]) -> tuple[int, int]:
        """Área útil aproximada para a imagem (descontando controles)."""
        w, h = win_size
        # margens e área de controles (título + combo + botões)
        pad_w = 40
        controls_h = 170
        fit_w = max(200, w - pad_w)
        fit_h = max(200, h - controls_h)
        return fit_w, fit_h

    def _scaled_png_bytes(path_png: str, max_w: int, max_h: int):
        """Retorna (bytes_png, meta_str). Se PIL ausente, retorna (None, meta)."""
        if not _HAS_PIL:
            return None, "PIL não instalado; exibindo tamanho original."
        try:
            img = Image.open(path_png)
            img.load()
            w, h = img.size
            if w <= 0 or h <= 0:
                return None, "Imagem inválida."
            scale = min(max_w / w, max_h / h, 1.0)
            new_w = max(1, int(w * scale))
            new_h = max(1, int(h * scale))
            if (new_w, new_h) != (w, h):
                img = img.resize((new_w, new_h), Image.LANCZOS)
            import io
            bio = io.BytesIO()
            img.save(bio, format="PNG")
            meta = f"{w}×{h} → {new_w}×{new_h}  (escala {scale:.2f})"
            return bio.getvalue(), meta
        except Exception as e:
            return None, f"Falha ao redimensionar: {e}"

    def _make_header(extra: str = "") -> str:
        base = f"{idx+1}/{len(plot_paths)}  -  {_safe_basename(plot_paths[idx])}"
        return f"{base}   |   {extra}" if extra else base

    # Tamanho inicial confortável (resizável)
    default_size = (1100, 820)

    layout = [
        [sg.Text(_make_header(), key="-PLOT_HDR-", font=("Helvetica", 10, "bold"), expand_x=True)],
        [sg.Image(key="-PLOT_IMG-", pad=(0, 0), expand_x=True, expand_y=True)],
        [sg.Combo([_safe_basename(p) for p in plot_paths],
                  default_value=_safe_basename(plot_paths[0]),
                  key="-PLOT_PICK-", readonly=True, enable_events=True, expand_x=True)],
        [sg.Button("⟵ Anterior", key="-PLOT_PREV-"),
         sg.Button("Próximo ⟶", key="-PLOT_NEXT-"),
         sg.Button("Ajustar", key="-PLOT_FIT-"),
         sg.Push(),
         sg.Button("Abrir arquivo", key="-PLOT_OPEN-"),
         sg.Button("Abrir pasta", key="-PLOT_FOLDER-"),
         sg.Button("Fechar", key="-PLOT_CLOSE-")]
    ]

    win = sg.Window(title, layout, modal=True, finalize=True, resizable=True,
                    keep_on_top=True, size=default_size)

    _last_meta = ""

    def _refresh(force_fit: bool = True):
        nonlocal _last_meta
        try:
            fit_w, fit_h = _compute_fit_area(win.size)
        except Exception:
            fit_w, fit_h = (1000, 650)

        meta = ""
        if force_fit:
            data, meta = _scaled_png_bytes(plot_paths[idx], fit_w, fit_h)
            _last_meta = meta or _last_meta
            if data is not None:
                win["-PLOT_IMG-"].update(data=data)
            else:
                # fallback: sem PIL, usa arquivo direto
                try:
                    win["-PLOT_IMG-"].update(filename=plot_paths[idx])
                except Exception:
                    pass
        else:
            # só troca arquivo (sem recalcular)
            try:
                win["-PLOT_IMG-"].update(filename=plot_paths[idx])
            except Exception:
                pass
            meta = _last_meta

        win["-PLOT_HDR-"].update(_make_header(meta))
        win["-PLOT_PICK-"].update(value=_safe_basename(plot_paths[idx]))

    # primeira renderização
    _refresh(force_fit=True)

    while True:
        ev, vals = win.read()
        if ev in (sg.WIN_CLOSED, "-PLOT_CLOSE-"):
            break
        if ev == "-PLOT_PREV-":
            idx = (idx - 1) % len(plot_paths)
            _refresh(force_fit=True)
        elif ev == "-PLOT_NEXT-":
            idx = (idx + 1) % len(plot_paths)
            _refresh(force_fit=True)
        elif ev == "-PLOT_PICK-":
            name = vals.get("-PLOT_PICK-")
            if name:
                for j, p in enumerate(plot_paths):
                    if _safe_basename(p) == name:
                        idx = j
                        _refresh(force_fit=True)
                        break
        elif ev == "-PLOT_FIT-":
            _refresh(force_fit=True)
        elif ev == "-PLOT_OPEN-":
            try:
                _open_in_os(os.path.abspath(plot_paths[idx]))
            except Exception as e:
                sg.popup(f"Não foi possível abrir o arquivo.\n{e}", keep_on_top=True)
        elif ev == "-PLOT_FOLDER-":
            try:
                _open_in_os(os.path.abspath(os.path.dirname(plot_paths[idx])))
            except Exception as e:
                sg.popup(f"Não foi possível abrir a pasta.\n{e}", keep_on_top=True)

    win.close()


def _open_in_os(path: str) -> bool:
    """Abre arquivo/pasta no SO (Windows/Linux/macOS)."""
    try:
        p = os.path.abspath(str(path))
        if sys.platform.startswith("win"):
            os.startfile(p)  # type: ignore[attr-defined]
            return True
        if sys.platform.startswith("darwin"):
            subprocess.Popen(["open", p])
            return True
        # Linux / outros
        subprocess.Popen(["xdg-open", p])
        return True
    except Exception:
        return False


def compare_target_result_window(base_dir: str = "."):
    """Permite comparar plots Target vs Result de duas execuções sem overwrite."""
    import re
    import glob

    def _list_runs() -> list[str]:
        runs = []
        for d in os.listdir(base_dir):
            if os.path.isdir(os.path.join(base_dir, d)) and re.match(r"^plots_\d{8}_\d{6}(?:_\d{2})?$", d):
                runs.append(d)
        runs.sort(key=lambda _d: os.path.getmtime(os.path.join(base_dir, _d)), reverse=True)
        return runs

    def _find_plot_in_run(run_dir: str) -> str | None:
        # prefer timestamped directory
        pat = os.path.join(base_dir, run_dir, "plot_target_vs_result*.png")
        cand = sorted(glob.glob(pat), key=lambda p: os.path.getmtime(p), reverse=True)
        if cand:
            return os.path.abspath(cand[0])
        return None

    runs = _list_runs()
    # compatibilidade: arquivo antigo na raiz
    legacy = None
    try:
        import glob as _g
        legacy_cand = sorted(_g.glob(os.path.join(base_dir, "plot_target_vs_result*.png")), key=lambda p: os.path.getmtime(p), reverse=True)
        if legacy_cand:
            legacy = os.path.abspath(legacy_cand[0])
    except Exception:
        legacy = None

    if not runs and not legacy:
        sg.popup("Nenhum plot Target vs Result encontrado.\nRode uma execução com 'Gerar gráficos úteis' habilitado.",
                 title="Comparar", keep_on_top=True)
        return

    # defaults: 2 runs mais recentes
    run_a = runs[0] if runs else "(arquivo antigo)"
    run_b = runs[1] if len(runs) > 1 else (runs[0] if runs else "(arquivo antigo)")

    items = runs.copy()
    if legacy:
        items.insert(0, "(arquivo antigo)")

    layout = [
        [sg.Text("🆚 Comparar Target x Result", font=("Helvetica", 12, "bold"))],
        [sg.Text("Execução A:"), sg.Combo(items, default_value=run_a, readonly=True, key="-RUN_A-", size=(28, 1)),
         sg.Button("Abrir pasta A", key="-OPEN_A-"), sg.Button("Ver plots A", key="-VIEW_A-")],
        [sg.Text("Execução B:"), sg.Combo(items, default_value=run_b, readonly=True, key="-RUN_B-", size=(28, 1)),
         sg.Button("Abrir pasta B", key="-OPEN_B-"), sg.Button("Ver plots B", key="-VIEW_B-")],
        [sg.Button("Comparar", key="-COMPARE-"), sg.Button("Abrir imagens externamente", key="-OPEN_EXT-"), sg.Push(), sg.Button("Fechar")],
        [sg.Text("Dica: os plots são salvos em pastas plots_YYYYMMDD_HHMMSS (ou ..._NN) para não sobrescrever.", font=("Helvetica", 9))],
    ]

    win = sg.Window("Comparar Target x Result", layout, modal=True, finalize=True, resizable=True, keep_on_top=True)

    def _resolve(item: str) -> tuple[str | None, str | None]:
        if item == "(arquivo antigo)":
            return legacy, os.path.dirname(legacy) if legacy else None
        p = _find_plot_in_run(item)
        folder = os.path.abspath(os.path.join(base_dir, item))
        return p, folder

    def _compare_in_gui(pathA: str, pathB: str):
        # janela simples lado-a-lado; usa PIL se disponível para ajustar
        try:
            from PIL import Image  # type: ignore
            _HAS_PIL = True
        except Exception:
            Image = None  # type: ignore
            _HAS_PIL = False

        def _scaled_bytes(path_png: str, max_w: int, max_h: int):
            if not _HAS_PIL:
                return None
            try:
                img = Image.open(path_png)
                img.load()
                w, h = img.size
                if w <= 0 or h <= 0:
                    return None
                scale = min(max_w / w, max_h / h, 1.0)
                nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
                if (nw, nh) != (w, h):
                    img = img.resize((nw, nh), Image.LANCZOS)
                import io
                bio = io.BytesIO()
                img.save(bio, format="PNG")
                return bio.getvalue()
            except Exception:
                return None

        wsize = (1300, 820)
        lay = [
            [sg.Text("A"), sg.Push(), sg.Text("B")],
            [sg.Column([[sg.Image(key="-IMG_A-", expand_x=True, expand_y=True)]], expand_x=True, expand_y=True),
             sg.VSeparator(),
             sg.Column([[sg.Image(key="-IMG_B-", expand_x=True, expand_y=True)]], expand_x=True, expand_y=True)],
            [sg.Text(os.path.basename(pathA), size=(55, 1)), sg.Push(), sg.Text(os.path.basename(pathB), size=(55, 1), justification="right")],
            [sg.Button("Ajustar", key="-FIT-"), sg.Push(), sg.Button("Fechar")],
        ]
        wcmp = sg.Window("Comparação: Target vs Result", lay, modal=True, finalize=True, resizable=True, keep_on_top=True, size=wsize)

        def _render():
            try:
                ww, hh = wcmp.size
            except Exception:
                ww, hh = wsize
            # metade para cada lado, descontando separador/margens
            max_w = max(200, int((ww - 80) / 2))
            max_h = max(200, int(hh - 160))
            da = _scaled_bytes(pathA, max_w, max_h)
            db = _scaled_bytes(pathB, max_w, max_h)
            if da is not None:
                wcmp["-IMG_A-"].update(data=da)
            else:
                wcmp["-IMG_A-"].update(filename=pathA)
            if db is not None:
                wcmp["-IMG_B-"].update(data=db)
            else:
                wcmp["-IMG_B-"].update(filename=pathB)

        _render()
        while True:
            ev2, _v2 = wcmp.read()
            if ev2 in (sg.WIN_CLOSED, "Fechar"):
                break
            if ev2 == "-FIT-":
                _render()
        wcmp.close()

    while True:
        ev, vals = win.read()
        if ev in (sg.WIN_CLOSED, "Fechar"):
            break
        a_item = vals.get("-RUN_A-", "")
        b_item = vals.get("-RUN_B-", "")
        pathA, folderA = _resolve(a_item)
        pathB, folderB = _resolve(b_item)

        if ev == "-OPEN_A-" and folderA:
            _open_in_os(folderA)
        elif ev == "-OPEN_B-" and folderB:
            _open_in_os(folderB)
        elif ev == "-VIEW_A-" and folderA:
            # abre todos os plots do run A
            try:
                import glob as _g
                ps = sorted(_g.glob(os.path.join(folderA, "*.png")), key=lambda p: os.path.getmtime(p))
                if ps:
                    plot_viewer_window(ps, title=f"Plots — {os.path.basename(folderA)}")
                else:
                    sg.popup("Nenhum PNG encontrado nesta pasta.", keep_on_top=True)
            except Exception as e:
                sg.popup(f"Falha ao abrir viewer.\n{e}", keep_on_top=True)
        elif ev == "-VIEW_B-" and folderB:
            try:
                import glob as _g
                ps = sorted(_g.glob(os.path.join(folderB, "*.png")), key=lambda p: os.path.getmtime(p))
                if ps:
                    plot_viewer_window(ps, title=f"Plots — {os.path.basename(folderB)}")
                else:
                    sg.popup("Nenhum PNG encontrado nesta pasta.", keep_on_top=True)
            except Exception as e:
                sg.popup(f"Falha ao abrir viewer.\n{e}", keep_on_top=True)
        elif ev == "-OPEN_EXT-":
            if not pathA or not pathB:
                sg.popup("Selecione duas execuções com plot Target vs Result disponível.", keep_on_top=True)
            else:
                _open_in_os(pathA)
                _open_in_os(pathB)
        elif ev == "-COMPARE-":
            if not pathA or not pathB:
                sg.popup("Selecione duas execuções com plot Target vs Result disponível.", keep_on_top=True)
            else:
                _compare_in_gui(pathA, pathB)

    win.close()




def output_summary_window(title: str, summary_text: str):
    # Mantido por compatibilidade (chamadas antigas)
    return output_summary_window_with_equations(title, summary_text, "", None)


def output_summary_window_with_equations(title: str, summary_text: str, math_text: str, plot_paths: list[str] | None = None):
    """Janela final com transparência da saída. Se math_text não estiver vazio, cria aba de Equações."""
    if not math_text:
        layout = [
            [sg.Text(title, font=("Helvetica", 12, "bold"))],
            [sg.Multiline(summary_text, size=(105, 24), font=("Consolas", 9), disabled=True)],
            [sg.Button("📊 Ver plots", key="-VIEW_PLOTS-", disabled=not bool(plot_paths)), sg.Button("Fechar", key="-CLOSE-")],
        ]
    else:
        layout = [
            [sg.Text(title, font=("Helvetica", 12, "bold"))],
            [sg.TabGroup([[
                sg.Tab("Resumo", [[sg.Multiline(summary_text, size=(105, 22), font=("Consolas", 9), disabled=True)]], expand_x=True, expand_y=True),
                sg.Tab("Equações", [[sg.Multiline(math_text, size=(105, 22), font=("Consolas", 9), disabled=True)]], expand_x=True, expand_y=True),
            ]], expand_x=True, expand_y=True)],
            [sg.Button("📊 Ver plots", key="-VIEW_PLOTS-", disabled=not bool(plot_paths)), sg.Button("Fechar", key="-CLOSE-")],
        ]

    win = sg.Window("Resumo de Saída", layout, modal=True, finalize=True, resizable=True)
    while True:
        ev, _ = win.read()
        if ev == "-VIEW_PLOTS-":
            if not plot_paths:
                sg.popup("Nenhum plot disponível para esta execução.", title="Plots", keep_on_top=True)
                continue
            ans = sg.popup_yes_no("Deseja abrir os plots desta execução em uma nova janela?", title="Ver plots", keep_on_top=True)
            if ans == "Yes":
                try:
                    plot_viewer_window(plot_paths, title="Plots da execução")
                except Exception as e:
                    sg.popup(f"Falha ao abrir viewer de plots.\n{e}", keep_on_top=True)
            continue
        if ev in (sg.WIN_CLOSED, "-CLOSE-"):
            win.close()
            return

def save_session(session_state, filename="gripp_config.json"):
    with open(filename, 'w') as f:
        json.dump(session_state, f, indent=2)
    return filename

def load_session(filename="gripp_config.json"):
    with open(filename, 'r') as f:
        return json.load(f)

def main_window(params, n_params, saved_values=None):
    # --- Opções de sensibilidade (nomes claros no UI, códigos internos estáveis) ---
    _SENS_METHOD_LABELS = {
        "central": "Central (diferença central)",
        "forward": "Progressiva (forward)",
        "backward": "Regressiva (backward)",
        "gripp_r_method": "GRIPP_R_METHOD (compatível com original)",
    }
    _SENS_METHOD_CODES = {v: k for k, v in _SENS_METHOD_LABELS.items()}

    _SENS_SCALE_LABELS = {
        "jacobian": "Jacobiano (dy/dθ)",
        "range": "Normalizado pela faixa (Δy/(max-min))",
        "dimensionless": "Adimensional ((θ/y)·dy/dθ)",
        # Compatibilidade:
        "raw": "Jacobiano (dy/dθ)",
    }
    _SENS_SCALE_CODES = {v: k for k, v in _SENS_SCALE_LABELS.items() if k != "raw"}

    def _norm_sens_method(v):
        if v is None:
            return "central"
        s = str(v)
        sl = s.lower()
        if sl in _SENS_METHOD_LABELS:
            return sl
        if s in _SENS_METHOD_CODES:
            return _SENS_METHOD_CODES[s]
        return "central"

    def _norm_sens_scale(v):
        if v is None:
            return "jacobian"
        s = str(v)
        sl = s.lower()
        if sl in _SENS_SCALE_LABELS:
            return "jacobian" if sl == "raw" else sl
        if s in _SENS_SCALE_CODES:
            return _SENS_SCALE_CODES[s]
        return "jacobian"

    def _sens_method_label(v):
        return _SENS_METHOD_LABELS[_norm_sens_method(v)]

    def _sens_scale_label(v):
        return _SENS_SCALE_LABELS[_norm_sens_scale(v)]

    defaults = {
        "-COMMAND-": "python direct_model.py",
        "-RESULT-": "result.dat",
        "-TARGET-": "alvo.txt",
        "-SIGMA-": "2.0",
        "-PPDIF-": "1.0",
        "-TRUE_PARMS-": ",".join(["1.0"] * n_params),
        "-SOLVER-": "L-BFGS-B",
        "-SOLVER_CONFIG-": "",
        "-SENS_METHOD-": "central",
        "-SENS_SCALE-": "jacobian",
    }
    if saved_values is None:
        saved_values = defaults.copy()
    else:
        _tmp = defaults.copy()
        _tmp.update(saved_values)
        saved_values = _tmp

    layout = [
        [sg.Text("🧮 Configuração Geral", font=("Helvetica", 12, "bold"))],
        [sg.Text("Comando do modelo direto:"), sg.Input(saved_values["-COMMAND-"], key="-COMMAND-", size=(30,1))],
        [sg.Text("Arquivo de resultado:"), sg.Input(saved_values["-RESULT-"], key="-RESULT-", size=(20,1))],
        [sg.Text("Arquivo alvo (observado):"), sg.Input(saved_values["-TARGET-"], key="-TARGET-", size=(20,1))],
        [sg.Text("Desvio do ruído (%):"), sg.Input(saved_values["-SIGMA-"], size=(10,1), key="-SIGMA-"),
         sg.Text("Perturbação sensibilidade (%):"), sg.Input(saved_values["-PPDIF-"], size=(10,1), key="-PPDIF-")],
        [sg.Text("Método do Jacobiano:"),
         sg.Combo(list(_SENS_METHOD_LABELS.values()),
                  default_value=_sens_method_label(saved_values.get("-SENS_METHOD-")),
                  key="-SENS_METHOD-", size=(22, 1)),
         sg.Text("Matriz:"),
         sg.Combo([_SENS_SCALE_LABELS["jacobian"], _SENS_SCALE_LABELS["range"], _SENS_SCALE_LABELS["dimensionless"]],
                  default_value=_sens_scale_label(saved_values.get("-SENS_SCALE-")),
                  key="-SENS_SCALE-", size=(34, 1))],
        [sg.Text("Parâmetros verdadeiros (para sintéticos):"), 
         sg.Input(saved_values["-TRUE_PARMS-"], key="-TRUE_PARMS-", size=(50,1))],
        [sg.Text("Método de otimização:"), 
         sg.Combo([
             "L-BFGS-B", "Dual Annealing", "Levenberg-Marquardt",
             "Luus-Jaakola", "CMA-ES", "Differential Evolution", "PSO (pyswarm)"
         ], default_value=saved_values["-SOLVER-"], key="-SOLVER-", size=(25,1))],
        [sg.Text("Configuração do solver (JSON ou dict):"), 
         sg.Input(saved_values["-SOLVER_CONFIG-"], key="-SOLVER_CONFIG-", size=(50,1))],
        [sg.Checkbox("Gerar gráficos úteis (PNG) ao final", default=True, key="-PLOTS-")],
        [sg.Text("Workers (núcleos):"), sg.Input("auto", size=(8,1), key="-NWORKERS-"),
         sg.Checkbox("Usar paralelismo (quando possível)", default=False, key="-PARALLEL-")],
        [sg.HSeparator()],
        [sg.Button("🎯 Gerar Dados Sintéticos"), sg.Button("📉 Calcular Custo"),
         sg.Button("📊 Coeficientes de Sensibilidade"), sg.Button("🔍 Resolver Problema Inverso")],
        [sg.Button("🆚 Comparar Target x Result")],
        [sg.Button("⏹️ Parar", key="-STOP-", disabled=True)],
        [sg.HSeparator()],
        [sg.Button("💾 Salvar Configuração"), sg.Button("📂 Carregar Configuração"),
         sg.Button("🏠 Voltar ao Início", key="🏠 Voltar ao Início"),
         sg.Button("ℹ️ Sobre o programa", key="ℹ️ Sobre o programa"),
         sg.Button("Sair", key="Sair")],
        [sg.Multiline(size=(85, 15), key="-OUTPUT-", font=("Consolas", 10), write_only=True, autoscroll=True)]
    ]
    return sg.Window("gripp_py - Problema Inverso", layout, finalize=True)


# -----------------------------------------------------------------------------
# Execução assíncrona (evita travar o GUI) + cancelamento
# -----------------------------------------------------------------------------

_OP_BUTTONS = [
    "🎯 Gerar Dados Sintéticos",
    "📉 Calcular Custo",
    "📊 Coeficientes de Sensibilidade",
    "🔍 Resolver Problema Inverso",
]


def _set_running(window, running: bool):
    """Habilita/desabilita botões durante execução."""
    for b in _OP_BUTTONS:
        try:
            window[b].update(disabled=running)
        except Exception:
            pass
    try:
        window["-STOP-"].update(disabled=not running)
    except Exception:
        pass


def _parse_nworkers(raw: str) -> int:
    raw = str(raw or "").strip().lower()
    if raw in ("", "auto", "max"):
        return max(1, os.cpu_count() or 1)
    try:
        v = int(raw)
        return max(1, v)
    except Exception:
        return max(1, os.cpu_count() or 1)


def _log(window, msg: str):
    """Log thread-safe: manda pro loop principal."""
    try:
        window.write_event_value("-WORKER_LOG-", msg)
    except Exception:
        # fallback (pode falhar se chamado fora da thread do GUI)
        try:
            window["-OUTPUT-"].print(msg)
        except Exception:
            pass


def _maybe_make_plots(event: str, config, values, summary_lines: list[str], start_ts: datetime.datetime | None = None) -> list[str]:
    """Gera gráficos simples para estudo quando possível.

    IMPORTANTE: não sobrescreve arquivos antigos. Cada execução escreve em
    uma pasta própria: plots_YYYYMMDD_HHMMSS.
    """
    if not bool(values.get("-PLOTS-", True)):
        return []

    try:
        from plots import plot_target_vs_result, plot_residuals, plot_cost_history, plot_sensitivity_norms, plot_convergence_best, plot_params_over_time, plot_param_path_2d, plot_param_path_pca
    except Exception:
        summary_lines.append("\nGráficos: matplotlib não disponível (instale: pip install matplotlib).")
        return []

    generated_plots: list[str] = []

    # Para evitar overwrite (principalmente em Target x Result),
    # salvamos TODOS os PNGs desta execução em uma pasta dedicada.
    run_tag = ""
    try:
        _st = start_ts if start_ts is not None else datetime.datetime.now()
        _ts = _st.strftime("%Y%m%d_%H%M%S")
        run_tag = _ts
        plots_dir = os.path.abspath(f"plots_{_ts}")
        # colisão rara: duas execuções no mesmo segundo
        if os.path.exists(plots_dir):
            for _k in range(1, 1000):
                _cand = os.path.abspath(f"plots_{_ts}_{_k:02d}")
                if not os.path.exists(_cand):
                    plots_dir = _cand
                    break
        os.makedirs(plots_dir, exist_ok=True)
        summary_lines.append(f"\nPlots salvos em: {os.path.basename(plots_dir)}/")
    except Exception:
        plots_dir = os.path.abspath(".")
        try:
            run_tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        except Exception:
            run_tag = ""

    def _p(name: str) -> str:
        return os.path.join(plots_dir, name)

    def _rel(path: str) -> str:
        try:
            return os.path.relpath(path, os.getcwd())
        except Exception:
            return str(path)

    # Convergência (histórico do custo) - útil em 'cost' e 'inverse'
    hist = getattr(config, "_cost_history", []) or []
    # Se o GUI foi reaberto ou o histórico em memória não está disponível,
    # tenta ler do CSV (quando existir).
    if not hist:
        try:
            ch = getattr(config, "cost_history_path", None)
            if ch and os.path.exists(str(ch)):
                import csv as _csv
                with open(str(ch), "r", encoding="utf-8") as _f:
                    r = _csv.DictReader(_f)
                    hist = [float(row.get("cost", "")) for row in r if row.get("cost")]
        except Exception:
            hist = hist or []
    if hist:
        out_png = _p("plot_cost_history.png")
        if plot_cost_history(hist, out_png):
            summary_lines.append(f"\nGráfico: {_rel(out_png)}")
            generated_plots.append(os.path.abspath(out_png))


    # Caminho/Trajetória dos parâmetros (somente se houver CSV com parâmetros)
    try:
        ch = getattr(config, "cost_history_path", None)
        if ch and os.path.exists(str(ch)):
            import csv as _csv
            import re as _re
            import numpy as _np
            with open(str(ch), "r", encoding="utf-8") as _f:
                r = _csv.DictReader(_f)
                fields = list(r.fieldnames or [])
                param_cols = [k for k in fields if k not in ("eval_id", "cost")]
                _eval = []
                _costs = []
                _P = []
                for row in r:
                    c = row.get("cost", "")
                    if c is None or str(c).strip() == "":
                        continue
                    _costs.append(float(c))
                    eid = row.get("eval_id", "")
                    try:
                        _eval.append(int(float(eid)))
                    except Exception:
                        _eval.append(len(_costs)-1)
                    if param_cols:
                        _P.append([float(row.get(k, "nan")) for k in param_cols])

            if _costs:
                out_png = _p("plot_convergence_best.png")
                if plot_convergence_best(_costs, out_png):
                    summary_lines.append(f"Gráfico: {_rel(out_png)}")
                    generated_plots.append(os.path.abspath(out_png))

            if _P and param_cols:
                P_arr = _np.asarray(_P, dtype=float)
                out_png = _p("plot_params_over_time.png")
                if plot_params_over_time(_eval, _costs, P_arr, param_cols, out_png):
                    summary_lines.append(f"Gráfico: {_rel(out_png)}")
                    generated_plots.append(os.path.abspath(out_png))

                if len(param_cols) >= 2:
                    def _safe(n: str) -> str:
                        n = _re.sub(r"[^0-9A-Za-z_\-]+", "_", str(n))
                        return n.strip("_") or "p"
                    out_png = _p(f"plot_path_{_safe(param_cols[0])}_vs_{_safe(param_cols[1])}.png")
                    if plot_param_path_2d(_eval, _costs, P_arr, param_cols, 0, 1, out_png):
                        summary_lines.append(f"Gráfico: {_rel(out_png)}")
                        generated_plots.append(os.path.abspath(out_png))

                if len(param_cols) >= 3:
                    out_png = _p("plot_path_pca.png")
                    if plot_param_path_pca(_costs, P_arr, out_png):
                        summary_lines.append(f"Gráfico: {_rel(out_png)}")
                        generated_plots.append(os.path.abspath(out_png))
    except Exception:
        pass

    # Se houver result/target no wd, faz overlay e resíduos
    try:
        from runner import read_result, read_target
        result = read_result(config)
        target = read_target(config)
        out1 = _p("plot_target_vs_result.png")
        out2 = _p("plot_residuals.png")
        ok1 = plot_target_vs_result(target, result, out1, subtitle=f"run {run_tag}")
        ok2 = plot_residuals(target, result, out2, subtitle=f"run {run_tag}")
        if ok1:
            summary_lines.append(f"Gráfico: {_rel(out1)}")
            generated_plots.append(os.path.abspath(out1))
        if ok2:
            summary_lines.append(f"Gráfico: {_rel(out2)}")
            generated_plots.append(os.path.abspath(out2))
    except Exception:
        pass

    # Sensibilidade: diagnóstico completo (para evitar "gráficos iguais")
    if event == "📊 Coeficientes de Sensibilidade":
        try:
            import numpy as _np
            import csv as _csv
            from plots import (
                plot_sensitivity_norms,
                plot_sensitivity_norms_compare,
                plot_sensitivity_ratio,
                plot_sensitivity_heatmap,
                plot_gradient_bars,
            )

            def _safe_name(s: str) -> str:
                import re as _re
                s = _re.sub(r"[^0-9A-Za-z_\-]+", "_", str(s)).strip("_")
                return s or "sens"

            mats = {}
            norms_by_label = {}
            if os.path.exists("jacobian_y.txt"):
                mats["Jacobiano (dy/dθ)"] = _np.loadtxt("jacobian_y.txt")
            if os.path.exists("sens_range.txt"):
                mats["Normalizado pela faixa (Δy/(max-min))"] = _np.loadtxt("sens_range.txt")
            if os.path.exists("sens_dimensionless.txt"):
                mats["Adimensional ((θ/y)·dy/dθ)"] = _np.loadtxt("sens_dimensionless.txt")

            # fallback: usa o arquivo principal caso algum esteja ausente
            if not mats and os.path.exists("coeficientes_sensibilidade.txt"):
                mats["Escolhido no GUI"] = _np.loadtxt("coeficientes_sensibilidade.txt")

            if mats:
                # nomes dos parâmetros
                # tenta obter nn a partir da primeira matriz válida
                anyA = next(iter(mats.values()))
                if len(getattr(anyA, "shape", ())) == 2:
                    nn = int(anyA.shape[1])
                else:
                    nn = int(getattr(config, "n_params", len(getattr(config, "parm_name", [])) or 0))
                names = getattr(config, "parm_name", [f"p{i+1}" for i in range(nn)])
                if len(names) != nn:
                    names = [f"p{i+1}" for i in range(nn)]

                # (preenchido abaixo)
                ymax = 0.0
                ymins = []
                for lab, A in mats.items():
                    A = _np.asarray(A, dtype=float)
                    if A.ndim != 2:
                        continue
                    nrm = _np.linalg.norm(A, axis=0)
                    norms_by_label[lab] = nrm
                    vmax = float(_np.nanmax(nrm)) if nrm.size else 0.0
                    ymax = max(ymax, vmax)
                    vmin = float(_np.nanmin(nrm[nrm > 0])) if _np.any(nrm > 0) else _np.nan
                    if vmin == vmin:
                        ymins.append(vmin)

                if norms_by_label:
                    # decide logscale apenas se realmente necessário
                    use_log = False
                    if ymins:
                        ymin = float(min(ymins))
                        if ymin > 0 and ymax / ymin > 200:
                            use_log = True

                    # 1) gráficos individuais com o MESMO ylim (para comparação honesta)
                    for lab, nrm in norms_by_label.items():
                        out = _p(f"plot_sensitivity_norms_{_safe_name(lab)}.png")
                        if plot_sensitivity_norms(
                            names,
                            nrm,
                            out,
                            ylabel="‖·‖₂",
                            title=f"Norma L2 por parâmetro — {lab}",
                            ylim=(ymax if (not use_log and ymax > 0) else None),
                            use_log=use_log,
                        ):
                            summary_lines.append(f"Gráfico: {_rel(out)}")
                            generated_plots.append(os.path.abspath(out))

                    # 2) comparação lado-a-lado (barras agrupadas)
                    out_cmp = _p("plot_sensitivity_norms_compare.png")
                    if plot_sensitivity_norms_compare(
                        names,
                        norms_by_label,
                        out_cmp,
                        ylim=(ymax if (not use_log and ymax > 0) else None),
                        use_log=use_log,
                    ):
                        summary_lines.append(f"Gráfico: {_rel(out_cmp)}")
                        generated_plots.append(os.path.abspath(out_cmp))

                    # 3) razão (range/jacobian) — explica por que às vezes é "igual"
                    if ("Jacobiano (dy/dθ)" in norms_by_label) and ("Normalizado pela faixa (Δy/(max-min))" in norms_by_label):
                        j = norms_by_label["Jacobiano (dy/dθ)"]
                        r = norms_by_label["Normalizado pela faixa (Δy/(max-min))"]
                        ratio = r / (_np.maximum(j, 1e-30))
                        out_ratio = _p("plot_sensitivity_ratio_range_over_jacobian.png")
                        if plot_sensitivity_ratio(
                            names,
                            ratio,
                            out_ratio,
                            ylabel="‖range‖ / ‖jacobian‖",
                            title="Razão de normas: (Δy/(max-min)) / (dy/dθ)",
                        ):
                            summary_lines.append(f"Gráfico: {_rel(out_ratio)}")
                            generated_plots.append(os.path.abspath(out_ratio))

                    # 4) heatmaps (úteis quando normas escondem padrões)
                    if "Jacobiano (dy/dθ)" in mats:
                        out_hm = _p("plot_sensitivity_heatmap_jacobian.png")
                        if plot_sensitivity_heatmap(mats["Jacobiano (dy/dθ)"], names, out_hm, title="Heatmap — Jacobiano (dy/dθ)"):
                            summary_lines.append(f"Gráfico: {_rel(out_hm)}")
                            generated_plots.append(os.path.abspath(out_hm))
                    if "Adimensional ((θ/y)·dy/dθ)" in mats:
                        out_hm = _p("plot_sensitivity_heatmap_dimensionless.png")
                        if plot_sensitivity_heatmap(mats["Adimensional ((θ/y)·dy/dθ)"], names, out_hm, title="Heatmap — Sensibilidade adimensional"):
                            summary_lines.append(f"Gráfico: {_rel(out_hm)}")
                            generated_plots.append(os.path.abspath(out_hm))

            # 5) gradiente do custo (SSE)
            grad_vec = None
            if os.path.exists("gradient_cost.txt"):
                grad_vec = _np.loadtxt("gradient_cost.txt").reshape(-1)
                outg = _p("plot_gradient_cost.png")
                if plot_gradient_bars(getattr(config, "parm_name", [f"p{i+1}" for i in range(grad_vec.size)]), grad_vec, outg):
                    summary_lines.append(f"Gráfico: {_rel(outg)}")
                    generated_plots.append(os.path.abspath(outg))

            # 6) relatório/tabela (para estudo)
            # tenta ler diagnósticos (passo real / clipping / assimetria)
            diag_rows = {}
            if os.path.exists("sensibilidade_info.txt"):
                try:
                    with open("sensibilidade_info.txt", "r", encoding="utf-8") as f:
                        for line in f:
                            if not line.strip() or line.startswith("Sensibilidade") or line.startswith("Método") or line.startswith("PPDIF") or line.startswith("Colunas"):
                                continue
                            parts = line.rstrip("\n").split("\t")
                            if len(parts) < 12:
                                continue
                            nm = parts[0]
                            diag_rows[nm] = parts
                except Exception:
                    diag_rows = {}

            # escreve CSV com normas e diagnósticos (quando disponíveis)
            try:
                # determina nomes
                base_names = None
                if mats:
                    anyA = next(iter(mats.values()))
                    if len(getattr(anyA, "shape", ())) == 2:
                        nn = int(anyA.shape[1])
                        base_names = getattr(config, "parm_name", [f"p{i+1}" for i in range(nn)])
                if base_names is None and os.path.exists("gradient_cost.txt"):
                    g = _np.loadtxt("gradient_cost.txt").reshape(-1)
                    base_names = getattr(config, "parm_name", [f"p{i+1}" for i in range(g.size)])

                if base_names:
                    out_csv = "sensitivity_summary.csv"
                    # rankings
                    abs_grad = _np.abs(grad_vec) if grad_vec is not None else None
                    with open(out_csv, "w", newline="", encoding="utf-8") as f:
                        w = _csv.writer(f)
                        w.writerow([
                            "name",
                            "theta0",
                            "min",
                            "max",
                            "theta_minus",
                            "theta_plus",
                            "step_minus",
                            "step_plus",
                            "step_total",
                            "clipped_minus",
                            "clipped_plus",
                            "asymmetry",
                            "norm2_jacobian",
                            "norm2_range",
                            "norm2_dimensionless",
                            "grad",
                            "abs_grad",
                        ])
                        for i, nm in enumerate(list(base_names)):
                            row = diag_rows.get(nm)
                            # defaults vazios
                            theta0 = row[1] if row else ""
                            pmin = row[2] if row else ""
                            pmax = row[3] if row else ""
                            thm = row[4] if row else ""
                            thp = row[5] if row else ""
                            sm = row[6] if row else ""
                            sp = row[7] if row else ""
                            st = row[8] if row else ""
                            cm = row[9] if row else ""
                            cp = row[10] if row else ""
                            asym = row[11] if row else ""
                            nj = norms_by_label.get("Jacobiano (dy/dθ)")
                            nr = norms_by_label.get("Normalizado pela faixa (Δy/(max-min))")
                            nd = norms_by_label.get("Adimensional ((θ/y)·dy/dθ)")
                            vj = float(nj[i]) if (nj is not None and i < len(nj)) else ""
                            vr = float(nr[i]) if (nr is not None and i < len(nr)) else ""
                            vd = float(nd[i]) if (nd is not None and i < len(nd)) else ""
                            gg = ""
                            ag = ""
                            if grad_vec is not None and i < grad_vec.size:
                                gg = float(grad_vec[i])
                                ag = float(abs_grad[i]) if abs_grad is not None else ""
                            w.writerow([nm, theta0, pmin, pmax, thm, thp, sm, sp, st, cm, cp, asym, vj, vr, vd, gg, ag])

                    # relatório texto com interpretações rápidas
                    out_txt = "sensitivity_report.txt"
                    try:
                        ppdif = float(getattr(config, "ppdif", 1.0))
                        theo = 2.0 * ppdif / 100.0
                    except Exception:
                        theo = None
                    # método usado para calcular o Jacobiano dy/dθ (em GRIPP_R_METHOD, usamos central internamente)
                    _method_main = str(getattr(config, "sensitivity_method", "central")).strip()
                    _m = _method_main.lower()
                    if _m.startswith("gripp_r"):
                        jac_method = "central"
                    elif ("forward" in _m) or ("progress" in _m):
                        jac_method = "forward"
                    elif ("backward" in _m) or ("regress" in _m):
                        jac_method = "backward"
                    elif "central" in _m:
                        jac_method = "central"
                    else:
                        jac_method = "central"

                    try:
                        with open(out_txt, "w", encoding="utf-8") as f:
                            f.write("Relatório de sensibilidade (diagnóstico)\n")
                            f.write(f"Método (matriz principal): {getattr(config,'sensitivity_method','central')}\n")
                            f.write(f"Método (Jacobiano dy/dθ): {jac_method}\n")
                            f.write(f"PPDIF: {getattr(config,'ppdif','')}\n")
                            if theo is not None:
                                f.write(f"Fator teórico esperado para 'range' (sem clipping): 2*PPDIF/100 = {theo:.6g}\n")
                            # clipping
                            clipped = 0
                            total = 0
                            for nm, parts in diag_rows.items():
                                try:
                                    total += 1
                                    if parts[9] == '1' or parts[10] == '1':
                                        clipped += 1
                                except Exception:
                                    pass
                            if total:
                                f.write(f"Parâmetros com clipping (min/max): {clipped}/{total}\n")
                            # razão observada
                            if ("Jacobiano (dy/dθ)" in norms_by_label) and ("Normalizado pela faixa (Δy/(max-min))" in norms_by_label):
                                j = norms_by_label["Jacobiano (dy/dθ)"]
                                r = norms_by_label["Normalizado pela faixa (Δy/(max-min))"]
                                ratio = r / (_np.maximum(j, 1e-30))
                                f.write("\nRazão de normas (range/jacobian):\n")
                                f.write(f"min={float(_np.nanmin(ratio)):.6g}  mediana={float(_np.nanmedian(ratio)):.6g}  max={float(_np.nanmax(ratio)):.6g}\n")
                                if theo is not None:
                                    f.write("Se min~mediana~max ~ fator teórico, então os gráficos tendem a parecer iguais (apenas reescala).\n")
                            # assimetria (não-linearidade)
                            try:
                                asym = []
                                for parts in diag_rows.values():
                                    try:
                                        v = float(parts[11])
                                        if v == v:
                                            asym.append(v)
                                    except Exception:
                                        pass
                                if asym:
                                    f.write("\nMétrica de assimetria (forward vs backward) por parâmetro:\n")
                                    f.write(f"min={min(asym):.6g}  mediana={_np.median(asym):.6g}  max={max(asym):.6g}\n")
                                    f.write("Valores altos sugerem não-linearidade local ou ruído numérico no passo.\n")
                            except Exception:
                                pass
                    except Exception:
                        pass

                    summary_lines.append("Arquivos: sensitivity_summary.csv, sensitivity_report.txt")
            except Exception:
                pass
        except Exception:
            pass

    return generated_plots


def _worker_execute(event, values, param_list, n, window, cancel_event: threading.Event, proceed_info: dict):
    """Roda a operação pesada em background e devolve um resumo pelo evento -WORKER_DONE-."""
    start_ts = proceed_info["start_ts"]
    dbg_to_cmd = proceed_info["dbg_to_cmd"]
    make_report = proceed_info["make_report"]
    plan_text = proceed_info["plan_text"]
    math_text_for_tabs = proceed_info["math_text"]

    config = None
    report_path = None

    try:
        # --- Configuração ---
        estimate_params = [p for p in param_list if p.get("estimate", True)]
        fixed_params = [p for p in param_list if not p.get("estimate", True)]

        config = GRIPPConfig()
        config.file_name = [p["file"] for p in param_list]
        config.folder_name = ["wd"] * n
        config.parm_name = []
        config.line_number = []
        config.parm_type = []
        config.is_vector = []
        config.attrib_str = []
        config.vector_sep = []
        config.parm_vector = []

        for p in param_list:
            config.parm_name.append(p["name"])
            config.line_number.append(p.get("line", 1))
            config.parm_type.append(1 if p["mode"] == "Palavra-chave" else 2)
            config.is_vector.append(p.get("is_vector", False))
            config.attrib_str.append(p.get("assign_separator", " = "))
            config.vector_sep.append(p.get("vector_separator", ";"))
            config.parm_vector.append(p.get("vector_index", 1))

        config.parm_min = [p["min"] for p in param_list]
        config.parm_max = [p["max"] for p in param_list]
        config.command = values["-COMMAND-"]
        config.result = values["-RESULT-"]
        config.target = values["-TARGET-"]
        config.ppdif = float(values["-PPDIF-"])
        # UI retorna labels legíveis; converte para códigos internos
        _meth = str(values.get("-SENS_METHOD-", "central"))
        _scale = str(values.get("-SENS_SCALE-", "jacobian"))
        _meth_map = {
            "Central (diferença central)": "central",
            "Progressiva (forward)": "forward",
            "Regressiva (backward)": "backward",
            "GRIPP_R_METHOD (compatível com original)": "gripp_r_method",
        }
        _scale_map = {
            "Jacobiano (dy/dθ)": "jacobian",
            "Normalizado pela faixa (Δy/(max-min))": "range",
            "Adimensional ((θ/y)·dy/dθ)": "dimensionless",
        }
        config.sensitivity_method = _meth_map.get(_meth, _meth.lower())
        _scale_code = _scale_map.get(_scale, _scale.lower())
        config.sensitivity_scale = "jacobian" if _scale_code == "raw" else _scale_code
        if str(config.sensitivity_method).lower() == "gripp_r_method":
            # Compatibilidade: no original S = (y_plus - y_minus)/(max-min)
            config.sensitivity_scale = "range"
        # Histórico persistente por execução (CSV)
        # Só faz sentido quando há avaliações do custo (COST/INVERSE).
        if event in ("📉 Calcular Custo", "🔍 Resolver Problema Inverso"):
            try:
                ts = start_ts.strftime("%Y%m%d_%H%M%S")
                config.cost_history_path = f"cost_history_{ts}.csv"
            except Exception:
                config.cost_history_path = None
        else:
            config.cost_history_path = None

        # Reinicia contadores/histórico por execução (transparência)
        try:
            import cost as _cost_mod
            _cost_mod.call_counter = 0
        except Exception:
            pass
        try:
            config._cost_history = []
        except Exception:
            pass

        # Debug / cancelamento / streaming
        config.verbose = bool(dbg_to_cmd)
        config.stream_output = bool(dbg_to_cmd)
        config.cancel_event = cancel_event

        # Relatório
        if make_report:
            ts = start_ts.strftime("%Y%m%d_%H%M%S")
            report_path = f"run_report_{ts}.txt"
            try:
                with open(report_path, "w", encoding="utf-8") as rf:
                    rf.write(plan_text)
                    rf.write("\n\n")
            except Exception:
                report_path = None

        # Valores iniciais
        all_init_vals = [p["init"] for p in param_list]
        estimate_init_vals = [p["init"] for p in estimate_params]
        estimate_min_vals = [p["min"] for p in estimate_params]
        estimate_max_vals = [p["max"] for p in estimate_params]
        solver = values.get("-SOLVER-", "L-BFGS-B")

        _log(window, f"▶️ Iniciando: {event}")
        if dbg_to_cmd:
            _log(window, "🪲 DEBUG ligado: saída do modelo + avaliações serão exibidas no terminal.")

        # --- Execução ---
        run_status = "SUCESSO"
        summary_extra = ""
        result_files = []

        if event == "🎯 Gerar Dados Sintéticos":
            true_vals = [float(x) for x in values["-TRUE_PARMS-"].split(",")]
            if len(true_vals) != n:
                raise ValueError(f"Forneça exatamente {n} parâmetros verdadeiros.")
            sigma = float(values["-SIGMA-"]) / 100.0
            synth = synthetic(config, true_vals, sigma)
            np.savetxt("alvo_sintetico.txt", synth, fmt="%.6f")
            result_files = ["alvo_sintetico.txt", "dados_sinteticos_info.txt"]
            summary_extra = f"Arquivo alvo sintético: alvo_sintetico.txt (N={len(synth)})"
            _log(window, "✅ Dados sintéticos gerados (alvo_sintetico.txt)")

        elif event == "📉 Calcular Custo":
            c = cost(all_init_vals, config)
            result_files = ["custo.txt"]
            summary_extra = f"Custo (SSE): {c:.6e}"
            _log(window, f"✅ Custo = {c:.6e}")

        elif event == "📊 Coeficientes de Sensibilidade":
            method_in = getattr(config, "sensitivity_method", "central")
            method_norm = normalize_sensitivity_method(method_in)
            # Para GRIPP_R_METHOD (compatibilidade histórica), o Jacobiano dy/dθ ainda é calculado
            # por diferenças finitas clássicas (passo real). A matriz histórica é gerada por sensitivity().
            jac_method = "central" if method_norm == "gripp_r_method" else method_norm

            # 1) Jacobiano dy/dθ (passo real)
            _jac_out = jacobian_y(
                config,
                all_init_vals,
                method=jac_method,
                step_percent=float(getattr(config, "ppdif", 1.0)),
                return_y_ref=True,
                return_diagnostics=True,
            )
            # (J, y_ref, diag)
            J, y_ref, diag = _jac_out  # type: ignore

            # 2) Gradiente do custo (SSE) usando o Jacobiano
            g = gradient_cost(config, all_init_vals, jac=J, y=y_ref)

            # 3) Sensibilidade adimensional (θ/y)*dy/dθ
            S_dim = dimensionless_sensitivity(config, all_init_vals, jac=J, y=y_ref)

            # 4) Matriz "range" (Δy/(max-min)) sempre salva para comparação
            try:
                theta = np.asarray(all_init_vals, dtype=float)
                pmin = np.asarray(getattr(config, "parm_min", []), dtype=float)
                pmax = np.asarray(getattr(config, "parm_max", []), dtype=float)
                prange = pmax - pmin
                th_plus = np.asarray(diag.get("theta_plus"), dtype=float)
                th_minus = np.asarray(diag.get("theta_minus"), dtype=float)
                denom_step = th_plus - th_minus
                scale_col = np.where(prange != 0, denom_step / prange, 0.0)
                S_range = J * scale_col[None, :]
            except Exception:
                S_range = None

            # Matriz "principal" conforme escala escolhida pelo usuário
            S = sensitivity(config, all_init_vals)

            # Salva saídas
            np.savetxt("jacobian_y.txt", J)
            np.savetxt("gradient_cost.txt", g)
            np.savetxt("sens_dimensionless.txt", S_dim)
            if S_range is not None:
                np.savetxt("sens_range.txt", S_range)
            np.savetxt("coeficientes_sensibilidade.txt", S)

            # Coeficientes de Sensibilidade (definição clássica): diag(SᵀS)
            # - S é a matriz principal salva em 'coeficientes_sensibilidade.txt' (escala escolhida no GUI)
            # - SᵀS (nn×nn) é a matriz normal (proporcional ao Hessiano aproximado em LSQ)
            # - diag(SᵀS) = ||S[:,i]||²; e ||S[:,i]||₂ é frequentemente reportado como "importância relativa"
            try:
                theta0 = np.asarray(all_init_vals, dtype=float).reshape(-1)
                sens_norms = np.linalg.norm(S, axis=0)              # ||S[:,i]||₂
                JTJ = (S.T @ S)                                      # SᵀS
                sens_diag = np.diag(JTJ)                             # diag(SᵀS) = ||S[:,i]||²
                sens_mod = theta0 * sens_norms                       # θ_i·||S[:,i]||₂ (coeficiente modificado)
                np.savetxt("jtj_sens.txt", JTJ)
                np.savetxt("sens_diag_jtj.txt", sens_diag)
                np.savetxt("sens_norms.txt", sens_norms)
                np.savetxt("sens_mod.txt", sens_mod)
            except Exception:
                JTJ = None
                sens_diag = None
                sens_norms = None
                sens_mod = None

            # Diagnósticos (clipping / passo real / assimetria)
            try:
                names = getattr(config, "parm_name", [f"p{i+1}" for i in range(J.shape[1])])
                with open("sensibilidade_info.txt", "w", encoding="utf-8") as f:
                    f.write("Sensibilidade - diagnósticos\n")
                    f.write(f"Método (matriz principal): {getattr(config,'sensitivity_method','central')}\n")
                    f.write(f"Método (Jacobiano dy/dθ): {jac_method}\n")
                    f.write(f"PPDIF (% da faixa): {float(getattr(config,'ppdif',1.0)):.6g}\n")
                    f.write("\nCoeficientes de sensibilidade (matriz principal S = coeficientes_sensibilidade.txt)\n")
                    f.write("  c_i = (SᵀS)_{ii} = ||S[:,i]||²\n")
                    f.write("  norma_i = ||S[:,i]||₂ = sqrt(c_i)\n")
                    f.write("  mod_i = θ_i · norma_i\n")
                    if sens_norms is not None and sens_mod is not None:
                        f.write("\nNormas das colunas (importância relativa):\n")
                        for i, nm in enumerate(names):
                            f.write(f"  ||∂f/∂{nm}|| = {sens_norms[i]:.6e}\n")
                        f.write("\nCoeficientes modificados de sensibilidade:\n")
                        for i, nm in enumerate(names):
                            f.write(f"  {nm}·||∂f/∂{nm}|| = {sens_mod[i]:.6e}\n")
                    if sens_diag is not None:
                        f.write("\nDiagonal de SᵀS (coeficientes c_i):\n")
                        for i, nm in enumerate(names):
                            f.write(f"  (SᵀS)_{{{nm},{nm}}} = {sens_diag[i]:.6e}\n")
                    f.write("\nArquivos extra gerados:\n")
                    f.write("  jtj_sens.txt\n  sens_diag_jtj.txt\n  sens_norms.txt\n  sens_mod.txt\n")

                    f.write("\n")
                    f.write("Colunas: nome, theta0, min, max, theta_minus, theta_plus, step_minus, step_plus, step_total, clipped_minus, clipped_plus, asymmetry\n")
                    pmin = np.asarray(getattr(config, "parm_min", []), dtype=float)
                    pmax = np.asarray(getattr(config, "parm_max", []), dtype=float)
                    for i, nm in enumerate(names):
                        f.write(
                            f"{nm}\t{diag['theta0'][i]:.12g}\t{pmin[i]:.12g}\t{pmax[i]:.12g}"
                            f"\t{diag['theta_minus'][i]:.12g}\t{diag['theta_plus'][i]:.12g}"
                            f"\t{diag['step_minus'][i]:.12g}\t{diag['step_plus'][i]:.12g}\t{diag['step_total'][i]:.12g}"
                            f"\t{int(bool(diag['clipped_minus'][i]))}\t{int(bool(diag['clipped_plus'][i]))}"
                            f"\t{diag['asymmetry'][i] if diag['asymmetry'][i]==diag['asymmetry'][i] else 'nan'}\n"
                        )
            except Exception:
                pass

            result_files = [
                "coeficientes_sensibilidade.txt",
                "jacobian_y.txt",
                "gradient_cost.txt",
                "sens_dimensionless.txt",
                "sensibilidade_info.txt",
            ]
            if S_range is not None:
                result_files.append("sens_range.txt")
            summary_extra = (
                f"Sensibilidade calculada. J: {J.shape[0]}x{J.shape[1]} | "
                f"método={getattr(config,'sensitivity_method','central')} | "
                f"escala={getattr(config,'sensitivity_scale','jacobian')}"
            )
            if sens_norms is not None and sens_mod is not None:
               _log(window, "\nNormas das colunas (importância relativa):\n")
               for i, nm in enumerate(names):
                   _log(window,f"  ||∂f/∂{nm}|| = {sens_norms[i]:.6e}\n")
               _log(window,"\nCoeficientes modificados de sensibilidade:\n")
               for i, nm in enumerate(names):
                   _log(window,f"  {nm}·||∂f/∂{nm}|| = {sens_mod[i]:.6e}\n")
            _log(window, "✅ Sensibilidade/Jacobiano/gradiente calculados")

        elif event == "🔍 Resolver Problema Inverso":
            if len(estimate_params) == 0:
                raise ValueError("Nenhum parâmetro marcado para estimação.")

            def cost_wrapper(estimate_vals):
                full_vals = []
                estimate_idx = 0
                for p in param_list:
                    if p.get("estimate", True):
                        full_vals.append(estimate_vals[estimate_idx])
                        estimate_idx += 1
                    else:
                        full_vals.append(p["init"])
                return cost(full_vals, config)

            try:
                solver_config = parse_solver_config(values.get("-SOLVER_CONFIG-", ""))
            except Exception:
                solver_config = {}

            # Multi-core strategy (safe): multi-start Luus-Jaakola in parallel
            use_parallel = bool(values.get("-PARALLEL-", False))
            n_workers = _parse_nworkers(values.get("-NWORKERS-", "auto"))

            if solver == "Luus-Jaakola" and use_parallel and n_workers > 1:
                from concurrent.futures import ThreadPoolExecutor, as_completed
                import tempfile
                import shutil

                starts = int(solver_config.get("starts", n_workers))
                max_iter = int(solver_config.get("max_iter", 200))
                reduction_factor = float(solver_config.get("reduction_factor", 0.95))
                seed0 = int(solver_config.get("seed", 42))

                _log(window, f"⚙️ Paralelismo: {starts} multi-starts em {n_workers} workers (Luus-Jaakola).")

                base_dir = os.getcwd()

                def _clone_and_run(k: int):
                    # Cria pasta isolada para evitar conflito de arquivos
                    tmp = tempfile.mkdtemp(prefix=f"gripp_run_{k}_")
                    # Copia apenas arquivos relevantes (inputs, alvo, scripts .py locais)
                    # Para casos simples (direct_model_*.py) isso é suficiente e rápido.
                    to_copy = set()
                    # inputs
                    for fp in config.file_name:
                        to_copy.add(fp)
                    # target
                    to_copy.add(config.target)
                    # scripts locais
                    for f in os.listdir(base_dir):
                        if f.endswith(".py"):
                            to_copy.add(f)
                    for f in to_copy:
                        src = os.path.join(base_dir, f)
                        if os.path.isfile(src):
                            shutil.copy2(src, os.path.join(tmp, os.path.basename(f)))

                    # config clone
                    local_cfg = GRIPPConfig()
                    for attr in dir(config):
                        if attr.startswith("__"):
                            continue
                        try:
                            setattr(local_cfg, attr, getattr(config, attr))
                        except Exception:
                            pass

                    local_cfg.folder_name = [tmp] * n
                    local_cfg.command_folder = tmp
                    local_cfg.result_folder = tmp
                    local_cfg.target_folder = tmp
                    local_cfg.verbose = bool(dbg_to_cmd)
                    local_cfg.stream_output = bool(dbg_to_cmd)
                    local_cfg.cancel_event = cancel_event

                    # Histórico do custo por start (salvo dentro da pasta tmp)
                    try:
                        local_cfg._cost_history = []
                        local_cfg.cost_history_path = os.path.join(tmp, f"cost_history_start_{k}.csv")
                    except Exception:
                        pass

                    def local_cost(est_vals):
                        return cost_wrapper(est_vals)

                    # Como cost_wrapper usa 'config', precisamos de wrapper que usa local_cfg.
                    def local_cost_wrapper(est_vals):
                        full_vals = []
                        estimate_idx = 0
                        for p in param_list:
                            if p.get("estimate", True):
                                full_vals.append(est_vals[estimate_idx])
                                estimate_idx += 1
                            else:
                                full_vals.append(p["init"])
                        return cost(full_vals, local_cfg)

                    res = luus_jaakola(
                        local_cost_wrapper,
                        bounds=list(zip(estimate_min_vals, estimate_max_vals)),
                        x0=estimate_init_vals,
                        max_iter=max_iter,
                        reduction_factor=reduction_factor,
                        seed=seed0 + k,
                    )

                    hist_local = getattr(local_cfg, "_cost_history", []) or []
                    hist_file = getattr(local_cfg, "cost_history_path", None)
                    return (res["fun"], res["x"], tmp, hist_local, hist_file)

                best = None
                best_tmp = None
                best_hist = None
                best_hist_file = None
                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    futs = [ex.submit(_clone_and_run, k) for k in range(starts)]
                    for fut in as_completed(futs):
                        fval, x, tmp, hst, hfile = fut.result()
                        _log(window, f"  • start terminou: custo={float(fval):.6e}")
                        if best is None or float(fval) < float(best[0]):
                            # limpa anterior
                            if best_tmp and os.path.isdir(best_tmp):
                                try:
                                    shutil.rmtree(best_tmp, ignore_errors=True)
                                except Exception:
                                    pass
                            best = (fval, x)
                            best_tmp = tmp
                            best_hist = hst
                            best_hist_file = hfile
                        else:
                            # descarta este tmp
                            try:
                                shutil.rmtree(tmp, ignore_errors=True)
                            except Exception:
                                pass

                estimate_res = {"x": best[1], "fun": float(best[0])}
                # mantém histórico do melhor start para plot/relatório
                try:
                    if best_hist is not None:
                        config._cost_history = list(best_hist)
                except Exception:
                    pass

                # Copia histórico CSV do melhor start para o diretório principal
                try:
                    import shutil
                    if best_hist_file and os.path.exists(str(best_hist_file)) and getattr(config, "cost_history_path", None):
                        shutil.copy2(str(best_hist_file), str(config.cost_history_path))
                except Exception:
                    pass
                _log(window, f"✅ Melhor start: custo={float(best[0]):.6e}")
                # Best tmp já foi limpo? Mantemos apenas resultados no diretório principal.
                if best_tmp and os.path.isdir(best_tmp):
                    try:
                        shutil.rmtree(best_tmp, ignore_errors=True)
                    except Exception:
                        pass

            elif solver == "Luus-Jaakola":
                lj_config = {
                    "max_iter": solver_config.get("max_iter", 500),
                    "reduction_factor": solver_config.get("reduction_factor", 0.95),
                    "seed": solver_config.get("seed", 42),
                }
                estimate_res = luus_jaakola(
                    cost_wrapper,
                    bounds=list(zip(estimate_min_vals, estimate_max_vals)),
                    x0=estimate_init_vals,
                    **lj_config
                )

            elif solver == "Differential Evolution":
                from scipy.optimize import differential_evolution
                de_config = {
                    "maxiter": solver_config.get("maxiter", 100),
                    "popsize": solver_config.get("popsize", 15),
                    "seed": solver_config.get("seed", 42),
                }
                # Atenção: paralelismo com DE só é seguro se seu comando/modelo não
                # escrever/ler arquivos compartilhados. Por isso, deixamos como opção avançada.
                if bool(values.get("-PARALLEL-", False)):
                    de_config["workers"] = _parse_nworkers(values.get("-NWORKERS-", "auto"))
                    de_config["updating"] = "deferred"
                    _log(window, f"⚠️ DE em paralelo (workers={de_config['workers']}). Garanta isolamento de arquivos.")

                result_obj = differential_evolution(
                    cost_wrapper,
                    bounds=list(zip(estimate_min_vals, estimate_max_vals)),
                    **de_config
                )
                estimate_res = {"x": result_obj.x, "fun": result_obj.fun}

            elif solver == "CMA-ES":
                import cma
                opts = cma.CMAOptions()
                opts["bounds"] = [estimate_min_vals, estimate_max_vals]
                opts["maxfevals"] = solver_config.get("maxfevals", 300)
                es = cma.CMAEvolutionStrategy(estimate_init_vals, 0.3, opts)
                while not es.stop():
                    X = es.ask()
                    fit = [cost_wrapper(x.tolist()) for x in X]
                    es.tell(X, fit)
                estimate_res = {"x": es.result.xbest, "fun": es.result.fbest}

            elif solver == "PSO (pyswarm)":
                try:
                    from pyswarm import pso
                except ImportError:
                    raise ImportError("Pacote 'pyswarm' não instalado. Execute: pip install pyswarm")
                lb, ub = estimate_min_vals, estimate_max_vals
                pso_config = {
                    "swarmsize": solver_config.get("swarmsize", 30),
                    "maxiter": solver_config.get("maxiter", 100),
                }
                xopt, fopt = pso(cost_wrapper, lb, ub, **pso_config)
                estimate_res = {"x": xopt, "fun": fopt}

            elif solver == "Dual Annealing":
                from scipy.optimize import dual_annealing
                da_config = {
                    "maxiter": solver_config.get("maxiter", 200),
                    "seed": solver_config.get("seed", 42),
                }
                res_obj = dual_annealing(
                    cost_wrapper,
                    bounds=list(zip(estimate_min_vals, estimate_max_vals)),
                    x0=estimate_init_vals,
                    **da_config
                )
                estimate_res = {"x": res_obj.x, "fun": res_obj.fun}

            elif solver == "Levenberg-Marquardt":
                from scipy.optimize import least_squares
                from .residuals import residuals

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

                lm_config = {"max_nfev": solver_config.get("max_nfev", 200)}
                res_obj = least_squares(residuals_wrapper, estimate_init_vals, method="lm", **lm_config)
                estimate_res = {"x": res_obj.x, "fun": float(np.sum(res_obj.fun ** 2))}

            else:  # L-BFGS-B
                from scipy.optimize import minimize
                lbfgs_config = {"maxiter": solver_config.get("maxiter", 100)}
                res_obj = minimize(
                    cost_wrapper,
                    x0=estimate_init_vals,
                    bounds=list(zip(estimate_min_vals, estimate_max_vals)),
                    method="L-BFGS-B",
                    options=lbfgs_config
                )
                estimate_res = {"x": res_obj.x, "fun": res_obj.fun}

            # Reconstrói solução completa
            full_solution = []
            estimate_idx = 0
            for p in param_list:
                if p.get("estimate", True):
                    full_solution.append(float(estimate_res["x"][estimate_idx]))
                    estimate_idx += 1
                else:
                    full_solution.append(float(p["init"]))

            # Escreve solução
            with open("solucao_inversa.txt", "w", encoding="utf-8") as f:
                f.write("SOLUÇÃO DO PROBLEMA INVERSO\n")
                for i, p in enumerate(param_list):
                    status = "(estimado)" if p.get("estimate", True) else "(fixo)"
                    f.write(f"{p['name']}: {full_solution[i]:.6f} {status}\n")
                f.write(f"Custo final: {float(estimate_res['fun']):.6e}\n")

            result_files = ["solucao_inversa.txt"]
            summary_extra = f"Custo final: {float(estimate_res['fun']):.6e}"
            _log(window, "✅ Problema inverso concluído (solucao_inversa.txt)")

        else:
            raise ValueError(f"Operação não reconhecida: {event}")

        # --- Resumo ---
        end_ts = datetime.datetime.now()
        duration = (end_ts - start_ts).total_seconds()
        summary_lines = []
        summary_lines.append("RESUMO DE SAÍDA (transparência de execução)")
        summary_lines.append("=" * 70)
        summary_lines.append(f"Status: {run_status}")
        summary_lines.append(f"Operação: {event}")
        summary_lines.append(f"Início: {start_ts.strftime('%Y-%m-%d %H:%M:%S')}")
        summary_lines.append(f"Fim:    {end_ts.strftime('%Y-%m-%d %H:%M:%S')}")
        summary_lines.append(f"Duração: {duration:.1f} s")
        if summary_extra:
            summary_lines.append("\nResumo:")
            summary_lines.append(f"  {summary_extra}")
        if report_path:
            summary_lines.append(f"\nRelatório: {report_path}")
        if result_files:
            summary_lines.append("\nArquivos (gerados/esperados):")
            for pth in result_files:
                summary_lines.append(f"  - {pth} ({'OK' if os.path.exists(pth) else 'não encontrado'})")

        # Histórico de custo (CSV) - só é esperado em COST/INVERSE.
        try:
            ch = getattr(config, "cost_history_path", None)
            if ch and os.path.exists(str(ch)):
                summary_lines.append(f"  - {ch} (OK)")
            elif ch and event in ("📉 Calcular Custo", "🔍 Resolver Problema Inverso"):
                summary_lines.append(f"  - {ch} (não encontrado — o histórico só aparece após a 1ª avaliação de custo)")
        except Exception:
            pass

        # Logs do último run (quando debug desligado)
        plot_paths: list[str] = []

        if getattr(config, "stream_output", False):
            summary_lines.append("\nObservação: DEBUG estava ativado; a saída foi exibida no terminal.")
        else:
            out = getattr(config, "_last_stdout", "") or ""
            if out:
                summary_lines.append("\nLogs do último run do modelo (tail):")
                summary_lines.append(out[-1200:])

        plot_paths = _maybe_make_plots(event, config, values, summary_lines, start_ts=start_ts)

        summary_text = "\n".join(summary_lines)
        if report_path:
            try:
                with open(report_path, "a", encoding="utf-8") as rf:
                    rf.write(summary_text)
                    rf.write("\n")
            except Exception:
                pass

        window.write_event_value("-WORKER_DONE-", {
            "ok": True,
            "operation": event,
            "summary": summary_text,
            "math": math_text_for_tabs,
            "plots": plot_paths,
        })

    except Exception as e:
        err = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        window.write_event_value("-WORKER_DONE-", {
            "ok": False,
            "operation": event,
            "summary": f"Falha: {str(e)}\n\n{err}",
            "math": math_text_for_tabs,
        })

    finally:
        try:
            if config is not None:
                restore_originals(config)
        except Exception:
            pass


def handle_operation(event, values, param_list, n, window):
    config = None
    start_ts = datetime.datetime.now()
    report_path = None
    math_text_for_tabs = ""

    # Resultado para tela de saída
    run_status = "SUCESSO"
    summary_extra = ""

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

        for p in param_list:
            config.parm_name.append(p["name"])
            config.line_number.append(p.get("line", 1))
            config.parm_type.append(1 if p["mode"] == "Palavra-chave" else 2)
            config.is_vector.append(p.get("is_vector", False))
            config.attrib_str.append(p.get("assign_separator", " = "))
            config.vector_sep.append(p.get("vector_separator", ";"))
            config.parm_vector.append(p.get("vector_index", 1))

        config.parm_min = [p["min"] for p in param_list]
        config.parm_max = [p["max"] for p in param_list]
        config.command = values["-COMMAND-"]
        config.result = values["-RESULT-"]
        config.target = values["-TARGET-"]
        config.ppdif = float(values["-PPDIF-"])
        # UI retorna labels legíveis; converte para códigos internos
        _meth = str(values.get("-SENS_METHOD-", "central"))
        _scale = str(values.get("-SENS_SCALE-", "jacobian"))
        _meth_map = {
            "Central (diferença central)": "central",
            "Progressiva (forward)": "forward",
            "Regressiva (backward)": "backward",
            "GRIPP_R_METHOD (compatível com original)": "gripp_r_method",
        }
        _scale_map = {
            "Jacobiano (dy/dθ)": "jacobian",
            "Normalizado pela faixa (Δy/(max-min))": "range",
            "Adimensional ((θ/y)·dy/dθ)": "dimensionless",
        }
        config.sensitivity_method = _meth_map.get(_meth, _meth.lower())
        _scale_code = _scale_map.get(_scale, _scale.lower())
        config.sensitivity_scale = "jacobian" if _scale_code == "raw" else _scale_code
        if str(config.sensitivity_method).lower() == "gripp_r_method":
            # Compatibilidade: no original S = (y_plus - y_minus)/(max-min)
            config.sensitivity_scale = "range"

        # Reinicia contadores/histórico por execução (transparência)
        try:
            import cost as _cost_mod
            _cost_mod.call_counter = 0
        except Exception:
            pass
        try:
            config._cost_history = []
        except Exception:
            pass
        # Histórico persistente por execução (CSV)
        # Só faz sentido quando há avaliações do custo (COST/INVERSE).
        if event in ("📉 Calcular Custo", "🔍 Resolver Problema Inverso"):
            try:
                ts = start_ts.strftime("%Y%m%d_%H%M%S")
                config.cost_history_path = f"cost_history_{ts}.csv"
            except Exception:
                config.cost_history_path = None
        else:
            config.cost_history_path = None

        # Valores iniciais
        all_init_vals = [p["init"] for p in param_list]
        estimate_init_vals = [p["init"] for p in estimate_params]
        estimate_min_vals = [p["min"] for p in estimate_params]
        estimate_max_vals = [p["max"] for p in estimate_params]

        # --- Transparência (entrada): confirmação antes de executar ---
        solver = values.get("-SOLVER-", "L-BFGS-B")
        solver_config_preview = {}
        if event == "🔍 Resolver Problema Inverso":
            try:
                solver_config_preview = parse_solver_config(values.get("-SOLVER_CONFIG-", ""))
            except Exception:
                solver_config_preview = {}

        plan_text = _build_run_plan(event, values, param_list, estimate_params, fixed_params, solver, solver_config_preview)
        _, math_text_for_tabs = _split_plan_math(plan_text)
        proceed, dbg_to_cmd, make_report = confirm_execution_window(plan_text)
        if not proceed:
            window["-OUTPUT-"].print("⏹️ Execução cancelada pelo usuário (antes de rodar).")
            return

        # Debug/verbosidade
        config.verbose = bool(dbg_to_cmd)        # prints do cost()
        config.stream_output = bool(dbg_to_cmd)  # stdout/stderr do modelo vai pro terminal

        if make_report:
            ts = start_ts.strftime("%Y%m%d_%H%M%S")
            report_path = f"run_report_{ts}.txt"
            try:
                with open(report_path, "w", encoding="utf-8") as rf:
                    rf.write(plan_text)
                    rf.write("\n\n")
            except Exception:
                report_path = None

        # --- Execução ---
        result_files = []
        if event == "🎯 Gerar Dados Sintéticos":
            true_vals = [float(x) for x in values["-TRUE_PARMS-"].split(",")]
            if len(true_vals) != n:
                raise ValueError(f"Forneça exatamente {n} parâmetros verdadeiros.")
            sigma = float(values["-SIGMA-"]) / 100.0
            synth = synthetic(config, true_vals, sigma)
            np.savetxt("alvo_sintetico.txt", synth, fmt="%.6f")
            window["-OUTPUT-"].print("✅ Dados sintéticos salvos em 'alvo_sintetico.txt'")
            window["-OUTPUT-"].print("📊 Primeiros valores:")
            for i, val in enumerate(synth[:10]):
                window["-OUTPUT-"].print(f"   [{i+1:2d}] {val:.6f}")
            if len(synth) > 10:
                window["-OUTPUT-"].print(f"   ... (+{len(synth)-10} valores)")
            result_files = ["alvo_sintetico.txt", "dados_sinteticos_info.txt"]
            summary_extra = f"Arquivo alvo sintético: alvo_sintetico.txt (N={len(synth)})"

        elif event == "📉 Calcular Custo":
            c = cost(all_init_vals, config)
            window["-OUTPUT-"].print("📉 FUNÇÃO DE CUSTO")
            window["-OUTPUT-"].print(f"   Valor: {c:.6e}")
            window["-OUTPUT-"].print(f"   Parâmetros usados: {all_init_vals}")
            result_files = ["custo.txt"]
            summary_extra = f"Custo (SSE): {c:.6e}"

        elif event == "📊 Coeficientes de Sensibilidade":
            S = sensitivity(config, all_init_vals)
            estimate_indices = [i for i, p in enumerate(param_list) if p.get("estimate", True)]
            window["-OUTPUT-"].print("📊 COEFICIENTES DE SENSIBILIDADE")
            if estimate_indices:
                S_filtered = S[:, estimate_indices]
                norms = np.linalg.norm(S_filtered, axis=0)
                window["-OUTPUT-"].print(f"   Dimensões: {S.shape[0]} observações × {len(estimate_indices)} parâmetros estimáveis")
                window["-OUTPUT-"].print("   Normas das colunas (importância relativa):")
                for j, idx in enumerate(estimate_indices):
                    name = param_list[idx]["name"]
                    window["-OUTPUT-"].print(f"   ‖∂f/∂{name}‖ = {norms[j]:.6e}")
            else:
                window["-OUTPUT-"].print("   Nenhum parâmetro marcado para estimação.")
            result_files = ["coeficientes_sensibilidade.txt"]
            summary_extra = f"Sensibilidade calculada. Matriz: {S.shape[0]}x{S.shape[1]}"

        elif event == "🔍 Resolver Problema Inverso":
            window["-OUTPUT-"].print("🔍 RESOLVENDO PROBLEMA INVERSO")
            window["-OUTPUT-"].print(f"   Método: {solver}")
            window["-OUTPUT-"].print(f"   Parâmetros a estimar: {[p['name'] for p in estimate_params]}")
            if fixed_params:
                window["-OUTPUT-"].print(f"   Parâmetros fixos: {[p['name'] for p in fixed_params]}")

            def cost_wrapper(estimate_vals):
                full_vals = []
                estimate_idx = 0
                for p in param_list:
                    if p.get("estimate", True):
                        full_vals.append(estimate_vals[estimate_idx])
                        estimate_idx += 1
                    else:
                        full_vals.append(p["init"])
                return cost(full_vals, config)

            try:
                solver_config = parse_solver_config(values.get("-SOLVER_CONFIG-", ""))
            except ValueError as e:
                window["-OUTPUT-"].print(f"⚠️ Configuração do solver ignorada: {str(e)}")
                solver_config = {}

            if solver == "CMA-ES":
                import cma
                opts = cma.CMAOptions()
                opts["bounds"] = [estimate_min_vals, estimate_max_vals]
                opts["maxfevals"] = solver_config.get("maxfevals", 300)
                es = cma.CMAEvolutionStrategy(estimate_init_vals, 0.3, opts)
                while not es.stop():
                    X = es.ask()
                    fit = [cost_wrapper(x.tolist()) for x in X]
                    es.tell(X, fit)
                estimate_res = {"x": es.result.xbest, "fun": es.result.fbest}

            elif solver == "Differential Evolution":
                from scipy.optimize import differential_evolution
                de_config = {
                    "maxiter": solver_config.get("maxiter", 100),
                    "popsize": solver_config.get("popsize", 15),
                    "seed": solver_config.get("seed", 42),
                }
                result_obj = differential_evolution(
                    cost_wrapper,
                    bounds=list(zip(estimate_min_vals, estimate_max_vals)),
                    **de_config
                )
                estimate_res = {"x": result_obj.x, "fun": result_obj.fun}

            elif solver == "PSO (pyswarm)":
                try:
                    from pyswarm import pso
                except ImportError:
                    raise ImportError("Pacote 'pyswarm' não instalado. Execute: pip install pyswarm")
                lb, ub = estimate_min_vals, estimate_max_vals
                pso_config = {
                    "swarmsize": solver_config.get("swarmsize", 30),
                    "maxiter": solver_config.get("maxiter", 100),
                }
                xopt, fopt = pso(cost_wrapper, lb, ub, **pso_config)
                estimate_res = {"x": xopt, "fun": fopt}

            elif solver == "Luus-Jaakola":
                lj_config = {
                    "max_iter": solver_config.get("max_iter", 500),
                    "reduction_factor": solver_config.get("reduction_factor", 0.95),
                    "seed": solver_config.get("seed", 42),
                }
                estimate_res = luus_jaakola(
                    cost_wrapper,
                    bounds=list(zip(estimate_min_vals, estimate_max_vals)),
                    x0=estimate_init_vals,
                    **lj_config
                )

            elif solver == "Dual Annealing":
                from scipy.optimize import dual_annealing
                da_config = {
                    "maxiter": solver_config.get("maxiter", 200),
                    "seed": solver_config.get("seed", 42),
                }
                res_obj = dual_annealing(
                    cost_wrapper,
                    bounds=list(zip(estimate_min_vals, estimate_max_vals)),
                    x0=estimate_init_vals,
                    **da_config
                )
                estimate_res = {"x": res_obj.x, "fun": res_obj.fun}

            elif solver == "Levenberg-Marquardt":
                from scipy.optimize import least_squares
                from .residuals import residuals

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

                lm_config = {"max_nfev": solver_config.get("max_nfev", 200)}
                res_obj = least_squares(residuals_wrapper, estimate_init_vals, method="lm", **lm_config)
                estimate_res = {"x": res_obj.x, "fun": float(np.sum(res_obj.fun ** 2))}

            else:  # L-BFGS-B
                from scipy.optimize import minimize
                lbfgs_config = {"maxiter": solver_config.get("maxiter", 100)}
                res_obj = minimize(
                    cost_wrapper,
                    x0=estimate_init_vals,
                    bounds=list(zip(estimate_min_vals, estimate_max_vals)),
                    method="L-BFGS-B",
                    options=lbfgs_config
                )
                estimate_res = {"x": res_obj.x, "fun": res_obj.fun}

            # Reconstrói solução completa
            full_solution = []
            estimate_idx = 0
            for p in param_list:
                if p.get("estimate", True):
                    full_solution.append(float(estimate_res["x"][estimate_idx]))
                    estimate_idx += 1
                else:
                    full_solution.append(float(p["init"]))

            window["-OUTPUT-"].print("✅ SOLUÇÃO DO PROBLEMA INVERSO")
            for i, p in enumerate(param_list):
                status = " (estimado)" if p.get("estimate", True) else " (fixo)"
                window["-OUTPUT-"].print(f"   {p['name']}: {full_solution[i]:.6f}{status}")
            window["-OUTPUT-"].print(f"   Custo final: {float(estimate_res['fun']):.6e}")

            initial_cost = cost(all_init_vals, config)
            improvement = None
            if initial_cost and initial_cost > 0:
                improvement = 100 * (1 - float(estimate_res["fun"]) / float(initial_cost))
                window["-OUTPUT-"].print(f"   Melhoria: {improvement:.2f}%")

            result_files = ["solucao_inversa.txt"]
            summary_extra = f"Custo final: {float(estimate_res['fun']):.6e}" + (f" | Melhoria: {improvement:.2f}%" if improvement is not None else "")

        else:
            window["-OUTPUT-"].print(f"⚠️ Operação não reconhecida: {event}")
            return

        # --- Transparência (saída): janela de resumo ---
        end_ts = datetime.datetime.now()
        duration = (end_ts - start_ts).total_seconds()
        summary_lines = []
        summary_lines.append("RESUMO DE SAÍDA (transparência de execução)")
        summary_lines.append("=" * 70)
        summary_lines.append(f"Status: {run_status}")
        summary_lines.append(f"Operação: {event}")
        summary_lines.append(f"Início: {start_ts.strftime('%Y-%m-%d %H:%M:%S')}")
        summary_lines.append(f"Fim:    {end_ts.strftime('%Y-%m-%d %H:%M:%S')}")
        summary_lines.append(f"Duração: {duration:.1f} s")
        if summary_extra:
            summary_lines.append("")
            summary_lines.append("Resumo:")
            summary_lines.append(f"  {summary_extra}")
        if report_path:
            summary_lines.append("")
            summary_lines.append(f"Relatório: {report_path}")

        if result_files:
            summary_lines.append("")
            summary_lines.append("Arquivos (gerados/esperados):")
            for pth in result_files:
                summary_lines.append(f"  - {pth} ({'OK' if os.path.exists(pth) else 'não encontrado'})")

        plot_paths: list[str] = []

        if getattr(config, "stream_output", False):
            summary_lines.append("")
            summary_lines.append("Observação: DEBUG no CMD estava ativado; a saída do modelo foi exibida no terminal (não capturada).")
        else:
            out = getattr(config, "_last_stdout", "") or ""
            err = getattr(config, "_last_stderr", "") or ""
            if out or err:
                summary_lines.append("")
                summary_lines.append("Logs do último run do modelo (tail):")
                if err:
                    summary_lines.append("STDERR:")
                    summary_lines.append(err[-1200:])
                if out:
                    summary_lines.append("STDOUT:")
                    summary_lines.append(out[-1200:])

        summary_text = "\n".join(summary_lines)
        if report_path:
            try:
                with open(report_path, "a", encoding="utf-8") as rf:
                    rf.write(summary_text)
                    rf.write("\n")
            except Exception:
                pass

        output_summary_window_with_equations("✅ Execução concluída", summary_text, math_text_for_tabs, plot_paths)

    except Exception as e:
        run_status = "FALHA"
        window["-OUTPUT-"].print(f"❌ Erro durante execução: {str(e)}")
        end_ts = datetime.datetime.now()
        duration = (end_ts - start_ts).total_seconds()
        summary_lines = []
        summary_lines.append("RESUMO DE SAÍDA (transparência de execução)")
        summary_lines.append("=" * 70)
        summary_lines.append(f"Status: {run_status}")
        summary_lines.append(f"Operação: {event}")
        summary_lines.append(f"Início: {start_ts.strftime('%Y-%m-%d %H:%M:%S')}")
        summary_lines.append(f"Fim:    {end_ts.strftime('%Y-%m-%d %H:%M:%S')}")
        summary_lines.append(f"Duração: {duration:.1f} s")
        summary_lines.append("")
        summary_lines.append("Erro:")
        summary_lines.append(str(e))

        if config is not None and (not getattr(config, "stream_output", False)):
            out = getattr(config, "_last_stdout", "") or ""
            err = getattr(config, "_last_stderr", "") or ""
            if out or err:
                summary_lines.append("")
                summary_lines.append("Logs do último run do modelo (tail):")
                if err:
                    summary_lines.append("STDERR:")
                    summary_lines.append(err[-1200:])
                if out:
                    summary_lines.append("STDOUT:")
                    summary_lines.append(out[-1200:])

        summary_text = "\n".join(summary_lines)
        if report_path:
            try:
                with open(report_path, "a", encoding="utf-8") as rf:
                    rf.write(summary_text)
                    rf.write("\n")
            except Exception:
                pass
        output_summary_window_with_equations("❌ Execução falhou", summary_text, math_text_for_tabs)

    finally:
        if config is not None:
            restore_originals(config)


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
            "-SOLVER_CONFIG-": "",
            "-SENS_METHOD-": "central",
            "-SENS_SCALE-": "jacobian"
        },
        'n_params': 3
    }

# Adicione esta variável global no início do arquivo, após os imports
_has_configured_problem = False


def run():
    """Função principal que pode ser chamada recursivamente para 'voltar ao início'."""
    global _has_configured_problem

    script_dir = os.path.dirname(os.path.abspath(__file__))
    imagem_path = os.path.join(script_dir, "assets/fluxo.png")
    if not os.path.exists(imagem_path):
        imagem_path = None
    
    if imagem_path:
        imagem_elemento = sg.Image(filename=imagem_path, key='-IMAGEM-')
    else:
        imagem_elemento = sg.Text("Imagem esquemática não encontrada", text_color='red', font=('Helvetica', 9))
    # --- Tela inicial: Carregar ou começar novo? ---
    layout_start = [
        [sg.Text("🧮 Bem-vindo ao gripp_py!", font=("Helvetica", 12, "bold"))],
        [sg.Text("Deseja carregar uma configuração existente?")],
        [sg.Button("📂 Carregar Configuração"),
         sg.Button("🆕 Novo Problema"),
         sg.Button("ℹ️ Sobre o programa")],
        [imagem_elemento]
    ]
    
    # Adiciona botão "Editar problema atual" se o usuário já configurou um problema
    if _has_configured_problem:
        layout_start.insert(2, [sg.Button("✏️ Editar problema atual")])
    
    win_start = sg.Window("gripp_py - Início", layout_start, finalize=True)
    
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

        # Execução em background (para não congelar o GUI)
        worker_thread = None
        cancel_event = threading.Event()
        running = False
        
        while True:
            event, values = window.read()
            
            # Logs vindos da thread
            if event == "-WORKER_LOG-":
                try:
                    window["-OUTPUT-"].print(values["-WORKER_LOG-"], end="\n")
                except Exception:
                    pass
                continue

            if event == "-WORKER_DONE-":
                payload = values.get("-WORKER_DONE-", {})
                running = False
                _set_running(window, False)
                try:
                    ok = bool(payload.get("ok", False))
                    summary_text = str(payload.get("summary", ""))
                    math_text = str(payload.get("math", ""))
                    plot_paths = payload.get("plots", []) or []
                    op = str(payload.get("operation", "")) or ""
                    # Para operações rápidas (sintético/custo/sensibilidade), não abrir janelas de resumo.
                    # Mantemos a janela de resumo apenas para "Resolver Problema Inverso".
                    if op == "🔍 Resolver Problema Inverso":
                        output_summary_window_with_equations("Resumo de Saída", summary_text, math_text, plot_paths)
                    else:
                        # Em caso de erro, mostre o resumo no console principal para não perder detalhes.
                        if not ok and summary_text:
                            window["-OUTPUT-"].print(summary_text)

                    if not ok:
                        window["-OUTPUT-"].print("❌ Execução terminou com erro. Veja detalhes na tela de saída.")
                except Exception:
                    pass
                continue

            if event == sg.WIN_CLOSED or event == "Sair":
                window.close()
                return
                
            elif event == "🏠 Voltar ao Início":
                if running:
                    window["-OUTPUT-"].print("⚠️ Há uma execução em andamento. Pare antes de voltar ao início.")
                    continue
                window.close()
                run()  # ← VOLTA AO INÍCIO!
                return
                
            elif event == "-STOP-":
                if running:
                    cancel_event.set()
                    window["-OUTPUT-"].print("⏹️ Cancelamento solicitado. Vou parar na próxima avaliação possível...")
                continue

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

            elif event == "🆚 Comparar Target x Result":
                try:
                    compare_target_result_window(".")
                except Exception as e:
                    window["-OUTPUT-"].print(f"❌ Falha ao abrir comparação: {e}")

            elif event in _OP_BUTTONS:
                if running:
                    window["-OUTPUT-"].print("⚠️ Já existe uma execução em andamento. Aguarde ou pare.")
                    continue

                # Salva inputs atuais no estado
                session_state['main_values'].update({k: values[k] for k in session_state['main_values'].keys() if k in values})

                # Monta plano e pede confirmação (transparência de entrada)
                estimate_params = [p for p in session_state['param_list'] if p.get("estimate", True)]
                fixed_params = [p for p in session_state['param_list'] if not p.get("estimate", True)]
                solver = values.get("-SOLVER-", "L-BFGS-B")
                solver_config_preview = {}
                if event == "🔍 Resolver Problema Inverso":
                    try:
                        solver_config_preview = parse_solver_config(values.get("-SOLVER_CONFIG-", ""))
                    except Exception:
                        solver_config_preview = {}

                plan_text = ""
                math_text_for_tabs = ""
                # Para operações rápidas (sintético/custo/sensibilidade) não mostrar tela intermediária.
                if event == "🔍 Resolver Problema Inverso":
                    plan_text = _build_run_plan(event, values, session_state['param_list'], estimate_params, fixed_params, solver, solver_config_preview)
                    _, math_text_for_tabs = _split_plan_math(plan_text)
                    proceed, dbg_to_cmd, make_report = confirm_execution_window(plan_text)
                    if not proceed:
                        window["-OUTPUT-"].print("⏹️ Execução cancelada pelo usuário (antes de rodar).")
                        continue
                else:
                    # defaults
                    dbg_to_cmd = False
                    make_report = False

                cancel_event.clear()
                running = True
                _set_running(window, True)

                proceed_info = {
                    "start_ts": datetime.datetime.now(),
                    "dbg_to_cmd": dbg_to_cmd,
                    "make_report": make_report,
                    "plan_text": plan_text,
                    "math_text": math_text_for_tabs,
                }

                worker_thread = threading.Thread(
                    target=_worker_execute,
                    args=(event, values, session_state['param_list'], session_state['n_params'], window, cancel_event, proceed_info),
                    daemon=True,
                )
                worker_thread.start()
                window["-OUTPUT-"].print("🚀 Execução iniciada em background...")

            else:
                # Atualiza estado geral mesmo para eventos não críticos
                try:
                    session_state['main_values'].update({k: values[k] for k in session_state['main_values'].keys() if k in values})
                except Exception:
                    pass

def main():
    """
    Entry point for the gripp-gui command.
    """
    run()

if __name__ == "__main__":
    main()
