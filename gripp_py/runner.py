# runner.py
import os
import sys
import time
import subprocess
import numpy as np

def _term_write(s: str):
    """Write to terminal if available (handles cases where sys.stdout is redirected)."""
    try:
        for stream in (getattr(sys, '__stdout__', None), sys.stdout):
            if stream is None:
                continue
            try:
                stream.write(s)
                stream.flush()
            except Exception:
                pass
    except Exception:
        pass

class ModelRunError(RuntimeError):
    pass

def _resolve_folder(folder_value: str) -> str:
    return os.getcwd() if (not folder_value or folder_value == "wd") else folder_value

def run_direct_model(config):
    """Run the direct model command defined in config."""
    if getattr(config, "isitPy", False):
        return

    cmd = getattr(config, "command", "")
    if not cmd or not str(cmd).strip():
        raise ValueError("config.command está vazio. Defina o comando do modelo direto.")

    cwd = _resolve_folder(getattr(config, "command_folder", "wd"))

    # When stream_output is enabled, we "tee" the child process output to the
    # user's terminal AND also keep a copy for the GUI summary.
    stream_to_terminal = bool(getattr(config, "stream_output", False))
    if stream_to_terminal:
        _term_write(f"\n$ {cmd}  (cwd={cwd})\n")
    stream_cb = getattr(config, "_stream_callback", None)  # optional(line:str)
    cancel_event = getattr(config, "cancel_event", None)

    # Use Popen so we can (a) stream and (b) allow cancellation mid-run.
    # NOTE: We intentionally merge STDERR into STDOUT to avoid deadlocks when the
    # child process writes a lot to STDERR (a common cause of "freezing").
    env = os.environ.copy()
    # Ajuda a ver logs "ao vivo" quando o comando é Python rodando em pipe.
    # Não prejudica outros executáveis.
    if stream_to_terminal:
        env.setdefault("PYTHONUNBUFFERED", "1")

    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
        env=env,
    )

    out_lines: list[str] = []
    err_lines: list[str] = []  # kept for backward compatibility (empty when merged)

    # Read combined stdout+stderr line-by-line.
    try:
        if proc.stdout is not None:
            for line in proc.stdout:
                out_lines.append(line)
                if stream_to_terminal:
                    try:
                        _term_write(line)
                    except Exception:
                        pass
                if callable(stream_cb):
                    try:
                        stream_cb(line)
                    except Exception:
                        pass
                if cancel_event is not None and getattr(cancel_event, "is_set", lambda: False)():
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                    raise ModelRunError("Execução cancelada pelo usuário (durante o modelo direto).")

        # Collect any remaining output (usually none because we drained line-by-line)
        stdout_rest, _ = proc.communicate(timeout=None)
        if stdout_rest:
            out_lines.append(stdout_rest)
            if stream_to_terminal:
                try:
                    _term_write(stdout_rest)
                except Exception:
                    pass
            if callable(stream_cb):
                try:
                    stream_cb(stdout_rest)
                except Exception:
                    pass

    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except Exception:
            pass
        raise ModelRunError("Timeout ao executar o modelo direto.")
    finally:
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass

    rc = int(proc.returncode or 0)
    stdout_text = "".join(out_lines)
    stderr_text = "".join(err_lines)
    setattr(config, "_last_stdout", stdout_text)
    setattr(config, "_last_stderr", stderr_text)
    setattr(config, "_last_returncode", rc)

    if rc != 0:
        msg = (
            "Falha ao executar o modelo direto.\n"
            f"Comando: {cmd}\n"
            f"CWD: {cwd}\n"
            f"Return code: {rc}\n"
        )
        if stderr_text:
            msg += "\nSTDERR (tail):\n" + stderr_text[-2000:]
        if stdout_text and not stderr_text:
            msg += "\nSTDOUT (tail):\n" + stdout_text[-2000:]
        raise ModelRunError(msg)

def read_result(config):
    folder = _resolve_folder(getattr(config, "result_folder", "wd"))
    fname = getattr(config, "result", "")
    path = os.path.join(folder, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Arquivo de resultado não encontrado: {path}")
    data = np.loadtxt(path)
    return data

def read_target(config):
    folder = _resolve_folder(getattr(config, "target_folder", "wd"))
    fname = getattr(config, "target", "")
    path = os.path.join(folder, fname)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Arquivo alvo (observações) não encontrado: {path}")
    data = np.loadtxt(path)
    return data

def ensure_same_shape(result, target):
    if np.shape(result) != np.shape(target):
        raise ValueError(f"Dimensão incompatível: result{np.shape(result)} vs target{np.shape(target)}")