# read_write.py
import os
import re

from .config import GRIPPConfig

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
        with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.read().splitlines()
        attr_name = f"my_{config.file_name[i]}"
        setattr(config, attr_name, lines)
    os.chdir(original_wd)

def _ensure_original_cache(config: 'GRIPPConfig'):
    if not hasattr(config, "_original_files"):
        # maps abs_path -> dict(bytes=..., newline="\n" or "\r\n")
        setattr(config, "_original_files", {})
    if not hasattr(config, "preserve_originals"):
        setattr(config, "preserve_originals", False)

def _detect_newline_style(raw: bytes) -> str:
    # Prefer CRLF if it appears in the file (Windows-style)
    return "\r\n" if b"\r\n" in raw else "\n"

def restore_originals(config: 'GRIPPConfig', clear_cache: bool = True):
    """
    Restaura os arquivos de entrada aos conteúdos originais capturados na primeira modificação.
    Preserva bytes e estilo de quebra de linha do arquivo original.
    """
    if getattr(config, "isitPy", False):
        return
    cache = getattr(config, "_original_files", None)
    if not cache:
        return
    for abs_path, meta in cache.items():
        raw = meta.get("bytes")
        if raw is None:
            continue
        folder = os.path.dirname(abs_path)
        os.makedirs(folder, exist_ok=True)
        with open(abs_path, "wb") as f:
            f.write(raw)
    if clear_cache:
        cache.clear()

def change_parm(config: 'GRIPPConfig', parm_values: list):
    """
    Modifica os arquivos de entrada com suporte a:
    - Palavra-chave com separador personalizado
    - Linha específica (1-based)
    - Dados vetoriais em ambos os modos

    Se config.preserve_originals == True, a primeira vez que um arquivo é alterado
    seu conteúdo original (bytes) é capturado para posterior restauração.
    """
    if len(parm_values) != len(config.file_name):
        raise ValueError("Número de parâmetros não corresponde ao número de arquivos.")

    _ensure_original_cache(config)
    original_wd = os.getcwd()

    for i in range(len(config.file_name)):
        folder = config.folder_name[i] if config.folder_name[i] != 'wd' else original_wd
        filepath = config.file_name[i]
        abs_path = os.path.abspath(os.path.join(folder, filepath))

        # Read
        newline_style = "\n"
        if config.isitPy:
            lines = getattr(config, f"my_{filepath}")
        else:
            with open(abs_path, "rb") as f:
                raw = f.read()
            newline_style = _detect_newline_style(raw)
            text = raw.decode("utf-8", errors="replace")
            lines = text.splitlines()

            # Capture original once (before any write)
            if getattr(config, "preserve_originals", False):
                cache = getattr(config, "_original_files")
                if abs_path not in cache:
                    cache[abs_path] = {"bytes": raw, "newline": newline_style}

        mode = config.parm_type[i]
        is_vector = config.is_vector[i] if hasattr(config, 'is_vector') and i < len(config.is_vector) else False
        new_value = parm_values[i]

        if mode == 1:  # Palavra-chave
            parm_name = config.parm_name[i]
            assign_sep = config.attrib_str[i] if hasattr(config, "attrib_str") and i < len(config.attrib_str) else " = "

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
                pattern = r'^\s*' + re.escape(parm_name) + r'\s*' + re.escape(assign_sep) + r'.*$'
                replacement = f"{parm_name}{assign_sep}{new_value}"
                lines = [re.sub(pattern, replacement, line) for line in lines]

        elif mode == 2:  # Número da linha
            line_num = config.line_number[i]
            if line_num < 1 or line_num > len(lines):
                raise IndexError(f"Linha {line_num} fora do intervalo do arquivo '{filepath}'.")

            if is_vector:
                vector_sep = config.vector_sep[i] if hasattr(config, 'vector_sep') and i < len(config.vector_sep) else ";"
                vector_index = config.parm_vector[i]

                current_line = lines[line_num - 1]
                vector_vals = current_line.split(vector_sep)
                if 1 <= vector_index <= len(vector_vals):
                    vector_vals[vector_index - 1] = str(new_value)
                    lines[line_num - 1] = vector_sep.join([v.strip() for v in vector_vals])
                else:
                    raise IndexError(f"Índice vetorial {vector_index} fora do intervalo (len={len(vector_vals)}) na linha {line_num}.")
            else:
                lines[line_num - 1] = str(new_value)

        else:
            raise ValueError(f"parm_type inválido: {mode}")

        # Write back
        if config.isitPy:
            setattr(config, f"my_{filepath}", lines)
        else:
            nl = getattr(getattr(config, "_original_files", {}).get(abs_path, {}), "get", lambda k, d=None: d)("newline", newline_style)
            # Always end with a newline (keeps behavior similar to original implementation)
            out_text = nl.join(lines) + nl
            with open(abs_path, "wb") as f:
                f.write(out_text.encode("utf-8"))
