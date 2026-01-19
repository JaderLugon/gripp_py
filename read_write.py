# read_write.py
import os
import re

def read_files(config):
    """Lê arquivos para memória (simula .GlobalEnv$my<file>)."""
    for i in range(len(config.file_name)):
        folder = config.folder_name[i] if config.folder_name[i] != 'wd' else os.getcwd()
        filepath = os.path.join(folder, config.file_name[i])
        with open(filepath, 'r') as f:
            lines = f.read().splitlines()
        attr_name = f"my_{config.file_name[i]}"
        setattr(config, attr_name, lines)

def change_parm(config, parm_values):
#    if len(parm_values) != len(config.file_name):
#        raise ValueError("Número de parâmetros ≠ número de arquivos.")
    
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

        line_num = config.line_number[i]
        parm_type = config.parm_type[i]
        parm_name = config.parm_name[i]
        new_value = parm_values[i]

        if line_num == 0:
            if parm_type == 1:
                pattern = re.escape(parm_name) + r'.*' + re.escape(config.attrib_str) + r'.*'
                replacement = f"{parm_name}{config.attrib_str}{new_value}"
                lines = [re.sub(pattern, replacement, line) for line in lines]
            elif parm_type == 2:
                idx_vec = config.parm_vector[i]
                for j, line in enumerate(lines):
                    if line.strip().startswith(parm_name):
                        parts = line.split(config.attrib_str)
                        if len(parts) == 2:
                            vector_vals = parts[1].strip().split()
                            if 1 <= idx_vec <= len(vector_vals):
                                vector_vals[idx_vec - 1] = str(new_value)
                                new_line = f"{parm_name}{config.attrib_str}{' '.join(vector_vals)}"
                                lines[j] = new_line
                        break
        else:
            lines[line_num - 1] = str(new_value)

        if config.isitPy:
            setattr(config, f"my_{filepath}", lines)
        else:
            with open(filepath, 'w') as f:
                f.write('\n'.join(lines) + '\n')
        
        os.chdir(original_wd)