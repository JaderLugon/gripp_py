# Local test guide (gripp_py patched)

This guide shows how to validate the core workflow on your machine (Windows / Linux / macOS).

## 1) Setup

### Option A) Virtual environment (recommended)

**Windows (PowerShell):**
```powershell
cd path\to\gripp_py-main_patched
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
```

**Linux/macOS (bash/zsh):**
```bash
cd path/to/gripp_py-main_patched
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install -r requirements.txt
```

### Option B) Conda
```bash
conda create -n gripp_py python=3.11 -y
conda activate gripp_py
pip install -r requirements.txt
```

## 2) Run the full self-test

This runs: compile + CLI cost + CLI sensitivity + CLI synthetic + CLI inverse (Luus-Jaakola) and verifies your `input.txt` was restored.

```bash
python selftest.py  # (v3+) correct argument ordering on Windows
```

Expected end:
- `OK: all tests passed and input.txt was preserved.`

## 3) Manual tests (CLI)

### Cost
```bash
python -u gripp_cli.py --mode cost \
  --n-params 3 \
  --files input.txt input.txt input.txt \
  --names A B C \
  --init-vals 0.5 1.0 40.0 \
  --min-vals 0.0 0.0 0.0 \
  --max-vals 2.0 5.0 100.0 \
  --command "python direct_model_1.py"
```
Outputs:
- `custo.txt`, `result.dat`

### Sensitivity
```bash
python -u gripp_cli.py --mode sensitivity \
  --n-params 3 \
  --files input.txt input.txt input.txt \
  --names A B C \
  --init-vals 0.5 1.0 40.0 \
  --min-vals 0.0 0.0 0.0 \
  --max-vals 2.0 5.0 100.0 \
  --command "python direct_model_1.py"
```
Output:
- `coeficientes_sensibilidade.txt`

### Synthetic data
```bash
python -u gripp_cli.py --mode synthetic \
  --n-params 3 \
  --files input.txt input.txt input.txt \
  --names A B C \
  --init-vals 0.5 1.0 40.0 \
  --min-vals 0.0 0.0 0.0 \
  --max-vals 2.0 5.0 100.0 \
  --true-vals 1.0 3.0 50.0 \
  --sigma 0.02 \
  --command "python direct_model_1.py"
```
Outputs:
- `alvo_sintetico.txt`, `dados_sinteticos_info.txt`

### Inverse (fast)
```bash
python -u gripp_cli.py --mode inverse \
  --n-params 3 \
  --files input.txt input.txt input.txt \
  --names A B C \
  --init-vals 0.5 1.0 40.0 \
  --min-vals 0.0 0.0 0.0 \
  --max-vals 2.0 5.0 100.0 \
  --command "python direct_model_1.py" \
  --result result.dat \
  --target alvo.txt \
  --solver "Luus-Jaakola" \
  --solver-config '{"max_iter":20,"reduction_factor":0.9,"seed":1}'
```
Output:
- `solucao_inversa.txt`

Additional transparency outputs (v8+):
- `cost_history_YYYYmmdd_HHMMSS.csv` (1 line per objective evaluation)
- `plot_cost_history.png` (if Matplotlib is installed)

## 4) Verify that inputs were preserved

**Windows:**
```powershell
certutil -hashfile input.txt SHA256
```

**Linux/macOS:**
```bash
sha256sum input.txt   # or: shasum -a 256 input.txt
```
Run a CLI command (cost/sensitivity/etc.) and compute the hash again. It should match.

## 5) GUI smoke test

```bash
python gripp.py
```

Inside the GUI you can:
- Load one of the sample configurations: `gripp_config_teste_1.json` (and 2/3)
- Run: Cost / Sensitivity / Synthetic / Inverse

If GUI doesn't open:
- Verify `pip install FreeSimpleGUI`
- On Linux, ensure Tk is available (system packages may be required).

