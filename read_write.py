# read_write.py
import os
import re

from config import GRIPPConfig

def read_files(config: 'GRIPPConfig'):
    """
    Lê todos os arquivos listados em config.file_name e os armazena
    como atributos no próprio objeto config (simulando .GlobalEnv$my<file>).
    Só é usado se config.isitPy == True, mas mantemos para compatibilidade.
    """
    original_wd = os.getcwd()
    for i in range(len(config.file_name)):
        folder = config.folder_name[i] if config.folder_name[i] != 'wd' else original_wd
        filepath = os.path.join(folder, config.file_name[i])
        with open(filepath, 'r') as f:
            lines = f.read().splitlines()
        # Armazena no próprio config como atributo dinâmico
        attr_name = f"my_{config.file_name[i]}"
        setattr(config, attr_name, lines)
    os.chdir(original_wd)

def change_parm(config: 'GRIPPConfig', parm_values: list):
    """
    Modifica os arquivos de entrada com suporte a:
    - Palavra-chave com separador personalizado
    - Linha específica
    - Dados vetoriais em ambos os modos
    """
    if len(parm_values) != len(config.file_name):
        raise ValueError("Número de parâmetros não corresponde ao número de arquivos.")

    original_wd = os.getcwd()

    for i in range(len(config.file_name)):
        folder = config.folder_name[i] if config.folder_name[i] != 'wd' else original_wd
        os.chdir(folder)
        filepath = config.file_name[i]

        if config.isitPy:
            lines = getattr(config, f"my_{filepath}")
        else:
            with open(filepath, 'r') as f:
                lines = f.read().splitlines()

        mode = config.parm_type[i]
        is_vector = config.is_vector[i] if hasattr(config, 'is_vector') and i < len(config.is_vector) else False
        new_value = parm_values[i]

        if mode == 1:  # Palavra-chave
            parm_name = config.parm_name[i]
            assign_sep = config.attrib_str[i] if i < len(config.attrib_str) else " = "
            
            if is_vector:
                vector_sep = config.vector_sep[i] if hasattr(config, 'vector_sep') and i < len(config.vector_sep) else ";"
                vector_index = config.parm_vector[i]
                
                for j, line in enumerate(lines):
                    if line.strip().startswith(parm_name):
                        if assign_sep in line:
                            name_part, value_part = line.split(assign_sep, 1)
                            if name_part.strip() == parm_name:
                                vector_vals = value_part.strip().split(vector_sep)
                                if 1 <= vector_index <= len(vector_vals):
                                    vector_vals[vector_index - 1] = str(new_value)
                                    new_value_part = vector_sep.join([v.strip() for v in vector_vals])
                                    lines[j] = f"{parm_name}{assign_sep}{new_value_part}"
                        break
            else:
                # Modo escalar
                pattern = re.escape(parm_name) + r'.*' + re.escape(assign_sep) + r'.*'
                replacement = f"{parm_name}{assign_sep}{new_value}"
                lines = [re.sub(pattern, replacement, line) for line in lines]
                
        elif mode == 2:  # Número da linha
            line_num = config.line_number[i]
            
            if is_vector:
                vector_sep = config.vector_sep[i] if hasattr(config, 'vector_sep') and i < len(config.vector_sep) else ";"
                vector_index = config.parm_vector[i]
                
                current_line = lines[line_num - 1]
                vector_vals = current_line.split(vector_sep)
                if 1 <= vector_index <= len(vector_vals):
                    vector_vals[vector_index - 1] = str(new_value)
                    lines[line_num - 1] = vector_sep.join([v.strip() for v in vector_vals])
            else:
                # Modo escalar
                lines[line_num - 1] = str(new_value)

        if config.isitPy:
            setattr(config, f"my_{filepath}", lines)
        else:
            with open(filepath, 'w') as f:
                f.write('\n'.join(lines) + '\n')

        os.chdir(original_wd)
        
        
        