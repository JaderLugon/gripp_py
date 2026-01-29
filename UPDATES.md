# gripp_py enhancements (patched copy)

This folder is a **non-destructive** patched copy of the original `gripp_py-main` codebase.
The original files remain unchanged.

## Implemented updates

1) **Input files preserved (no loss of originals)**
- When `config.preserve_originals=True` (default), the first time GRIPP edits an input file, the original **raw bytes** are cached.
- At the end of a CLI/GUI operation, inputs are automatically restored via `restore_originals(config)`.
- This preserves **CRLF vs LF** line endings and exact original bytes.

2) **Vector parameter editing fixed**
- Fixed a bug in `read_write.change_parm()` where `value_part` was referenced but never defined.
- Vector updates now correctly replace the selected element while keeping delimiters and whitespace consistent.

3) **Reduced duplicated / redundant runs**
- `sensitivity()` no longer runs the direct model redundantly just to “restore” after each parameter perturbation.
  (Files are restored at the end, and input restoration handles the final clean state.)

4) **More robust model execution**
- Added `runner.py` to centralize model execution and IO (`run_direct_model`, `read_result`, `read_target`).
- Uses `subprocess.run(..., cwd=...)` and provides clear diagnostics on failures (return code + stderr tail).

5) **GUI stability improvements**
- Removed duplicated config creation in `handle_operation()` and removed a dead/incorrect branch (`"Vetor com separador"`).
- `parse_solver_config()` now uses `ast.literal_eval` instead of `eval`.

6) **Safer defaults in config**
- `GRIPPConfig` now initializes separator/vector fields as lists (`attrib_str`, `is_vector`, `vector_sep`, etc.)
- Added `verbose` and `preserve_originals` quality-of-life flags (defaults: True).

## Quick verification (what was executed)

- `python gripp_cli.py --mode cost ...` (OK)
- `python gripp_cli.py --mode sensitivity ...` (OK)
- `python gripp_cli.py --mode inverse --solver Luus-Jaakola --solver-config {"max_iter":5,...}` (OK)
- Vector edit + restore test with CRLF preservation (OK)
- `python -m py_compile *.py` (OK)


## Patch v3
- Fixed selftest command order on Windows (Python was receiving `--mode` before the script).
- Made `--command` robust by quoting the Python executable in the selftest.


## Patch v4–v6 (GUI transparency)

### v4
- Added an **input confirmation window** before running any operation.
- Added a toggle to stream **DEBUG output to the terminal** (stdout/stderr + cost evaluations).
- Added a final **output summary window** (files produced + tail logs).
- Added optional `run_report_*.txt` that stores the plan + summary.

### v5
- Added an **Equações** tab in the input confirmation window, showing the math used by GRIPP:
  - cost (SSE), residuals, sensitivity finite-differences, synthetic noise model, solver notes.

### v6
- Extended the **Equações** tab to the **output summary window** as well (transparency on both entry and exit).
- Refactored plan/equation splitting into a shared helper to keep behavior consistent across windows.

## Patch v7
- Added optional plotting utilities (`plots.py`) to generate study plots (PNG) without requiring extra steps.
- Added parallel **multi-start** strategy for Luus-Jaakola (safe concurrency with isolated temp folders)
  to leverage multiple CPU cores when the direct model is file-based.

## Patch v8
- **Plots without freezing**: force Matplotlib backend `Agg` (headless) to avoid Windows GUI/thread deadlocks.
- **Cost history CSV**: each run writes `cost_history_YYYYmmdd_HHMMSS.csv` containing `(eval_id, cost, params...)`.
- **Live debug for Python models**: when DEBUG-to-terminal is enabled, the direct model is executed with
  `PYTHONUNBUFFERED=1` to reduce output buffering.


## v13
- Plot viewer: redimensionamento proporcional automático para caber na janela (Pillow), com fallback sem redimensionar.
- Botão "Ajustar" no viewer para recalcular o fit após resize.
- requirements.txt inclui matplotlib e pillow.

## v14
- Novos gráficos de estudo (trajetória dos parâmetros): convergência best-so-far, parâmetros vs avaliação, caminho 2D e PCA (a partir do cost_history_*.csv).
- Viewer de plots passa a incluir esses gráficos automaticamente quando houver histórico com parâmetros.
- Script `plot_trajectory.py` para gerar os mesmos gráficos via linha de comando.
