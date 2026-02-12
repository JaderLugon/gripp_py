"""plots.py

Utilitários de gráficos para estudo/diagnóstico.

Tudo aqui é opcional: se matplotlib não estiver instalado, o GUI segue funcionando.

IMPORTANTE (GUI + threads no Windows):
- O GRIPP pode executar tarefas pesadas em threads de background.
- Backends interativos do Matplotlib (Tk/Qt) NÃO são confiáveis fora da thread
  principal e podem causar travamentos.
- Por isso, aqui forçamos o backend "Agg" (headless), salvando apenas PNG.
"""

from __future__ import annotations

from typing import Sequence, Optional


def _try_import_mpl():
    """Importa matplotlib de forma segura (sem backend interativo)."""
    try:
        import matplotlib
        # Força backend não-interativo para evitar travamentos em threads.
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt  # type: ignore
        # Evita warning de muitas figuras abertas
        try:
            matplotlib.rcParams["figure.max_open_warning"] = 0
        except Exception:
            pass
        return plt
    except Exception:
        return None


def plot_target_vs_result(target, result, out_png: str, subtitle: str | None = None) -> bool:
    """Overlay target vs result.

    subtitle: texto opcional (ex.: timestamp do run) para facilitar comparação.
    """
    plt = _try_import_mpl()
    if plt is None:
        return False
    plt.figure()
    plt.plot(target, label="target")
    plt.plot(result, label="result")
    plt.xlabel("índice")
    plt.ylabel("valor")
    if subtitle:
        plt.title(f"Target vs Result\n{subtitle}")
    else:
        plt.title("Target vs Result")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()
    return True


def plot_residuals(target, result, out_png: str, subtitle: str | None = None) -> bool:
    plt = _try_import_mpl()
    if plt is None:
        return False
    res = (result - target)
    plt.figure()
    plt.plot(res)
    plt.xlabel("índice")
    plt.ylabel("resíduo (result-target)")
    if subtitle:
        plt.title(f"Resíduos\n{subtitle}")
    else:
        plt.title("Resíduos")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()
    return True


def plot_cost_history(cost_history: Sequence[float], out_png: str) -> bool:
    """Plota custo por avaliação.

    Observação: se houver só 1 ponto, usamos marcador para não "sumir".
    Também plota a curva de melhor custo acumulado (best-so-far), útil para
    leitura de convergência.
    """
    plt = _try_import_mpl()
    if plt is None:
        return False
    if not cost_history:
        return False

    try:
        import numpy as np
        y = np.asarray(list(cost_history), dtype=float)
        x = np.arange(1, len(y) + 1)
        best = np.minimum.accumulate(y)
    except Exception:
        # fallback sem numpy
        y = list(cost_history)
        x = list(range(1, len(y) + 1))
        best = []
        cur = None
        for v in y:
            cur = v if cur is None else (v if v < cur else cur)
            best.append(cur)

    plt.figure()
    plt.plot(x, y, "o-", linewidth=1, label="custo")
    if len(y) > 1:
        plt.plot(x, best, "o-", linewidth=1, label="melhor até agora")
    plt.xlabel("avaliação")
    plt.ylabel("custo (SSE)")
    plt.title("Convergência: custo por avaliação")
    # Logscale ajuda quando custo varia por ordens de magnitude
    try:
        if len(y) > 2:
            y_min = float(min(y))
            y_max = float(max(y))
            if y_min > 0 and (y_max / y_min) > 50:
                plt.yscale("log")
    except Exception:
        pass
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()
    return True


def plot_sensitivity_norms(
    names: Sequence[str],
    norms: Sequence[float],
    out_png: str,
    ylabel: str = "‖∂f/∂p‖",
    title: str = "Importância relativa (norma da sensibilidade)",
    ylim: Optional[float] = None,
    use_log: bool = False,
) -> bool:
    plt = _try_import_mpl()
    if plt is None:
        return False
    if not names or not norms:
        return False
    plt.figure()
    plt.bar(range(len(norms)), list(norms))
    plt.xticks(range(len(names)), list(names), rotation=30, ha="right")
    plt.ylabel(str(ylabel))
    plt.title(str(title))
    if ylim is not None:
        try:
            plt.ylim(0, float(ylim))
        except Exception:
            pass
    if use_log:
        try:
            plt.yscale("log")
        except Exception:
            pass
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()
    return True


def plot_sensitivity_norms_compare(
    names: Sequence[str],
    norms_by_label: dict,
    out_png: str,
    ylim: Optional[float] = None,
    use_log: bool = False,
) -> bool:
    """Compara normas (por parâmetro) para múltiplas matrizes.

    norms_by_label: dict(label -> array_like norms)
    """
    plt = _try_import_mpl()
    if plt is None:
        return False
    if not names or not norms_by_label:
        return False

    labels = list(norms_by_label.keys())
    k = len(labels)
    if k == 0:
        return False

    try:
        import numpy as np
        N = len(names)
        x = np.arange(N)
        width = 0.8 / max(k, 1)
        plt.figure(figsize=(max(8, N * 0.55), 4.8))
        for j, lab in enumerate(labels):
            v = np.asarray(norms_by_label[lab], dtype=float).reshape(-1)
            if v.size != N:
                continue
            plt.bar(x + (j - (k - 1) / 2) * width, v, width=width, label=str(lab))
        plt.xticks(x, list(names), rotation=30, ha="right")
        plt.ylabel("norma")
        plt.title("Comparação de normas por matriz")
        if ylim is not None:
            try:
                plt.ylim(0, float(ylim))
            except Exception:
                pass
        if use_log:
            try:
                plt.yscale("log")
            except Exception:
                pass
        plt.grid(True, axis="y", alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out_png, dpi=200, bbox_inches="tight")
        plt.close()
        return True
    except Exception:
        try:
            plt.close()
        except Exception:
            pass
        return False


def plot_sensitivity_ratio(
    names: Sequence[str],
    ratio: Sequence[float],
    out_png: str,
    ylabel: str = "razão",
    title: str = "Razão entre métricas",
) -> bool:
    plt = _try_import_mpl()
    if plt is None:
        return False
    if not names or not ratio:
        return False
    try:
        import numpy as np
        r = np.asarray(list(ratio), dtype=float).reshape(-1)
        x = np.arange(r.size)
        plt.figure(figsize=(max(8, r.size * 0.55), 4.2))
        plt.plot(x, r, "o-", linewidth=1)
        plt.xticks(x, list(names), rotation=30, ha="right")
        plt.ylabel(str(ylabel))
        plt.title(str(title))
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_png, dpi=200, bbox_inches="tight")
        plt.close()
        return True
    except Exception:
        try:
            plt.close()
        except Exception:
            pass
        return False


def plot_sensitivity_heatmap(
    S,
    names: Sequence[str],
    out_png: str,
    title: str = "Mapa de calor (sensibilidade)",
    max_rows: int = 2500,
    robust_percentile: float = 99.0,
) -> bool:
    """Heatmap da matriz S (linhas=saída, colunas=parâmetros).

    Para evitar imagens gigantescas, faz downsample de linhas se necessário.
    Usa escala robusta (percentil) para evitar saturação por outliers.
    """
    plt = _try_import_mpl()
    if plt is None:
        return False
    try:
        import numpy as np
        A = np.asarray(S, dtype=float)
        if A.ndim != 2:
            return False
        mm, nn = A.shape
        if nn == 0 or mm == 0:
            return False

        # Downsample de linhas (saídas)
        if mm > max_rows:
            idx = np.linspace(0, mm - 1, max_rows).astype(int)
            A2 = A[idx, :]
        else:
            A2 = A

        # Escala robusta
        finite = np.isfinite(A2)
        if not np.any(finite):
            return False
        vals = np.abs(A2[finite])
        vmax = float(np.percentile(vals, robust_percentile)) if vals.size else 1.0
        if vmax <= 0:
            vmax = 1.0

        plt.figure(figsize=(max(8, nn * 0.7), 5.0))
        plt.imshow(A2, aspect="auto", vmin=-vmax, vmax=vmax)
        plt.colorbar(label="sensibilidade (escala robusta)")
        plt.xticks(range(len(names)), list(names), rotation=30, ha="right")
        plt.yticks([])
        plt.title(str(title) + (f" (linhas amostradas: {A2.shape[0]}/{mm})" if mm > max_rows else ""))
        plt.tight_layout()
        plt.savefig(out_png, dpi=200, bbox_inches="tight")
        plt.close()
        return True
    except Exception:
        try:
            plt.close()
        except Exception:
            pass
        return False


def plot_gradient_bars(
    names: Sequence[str],
    grad: Sequence[float],
    out_png: str,
    title: str = "Gradiente do custo (SSE)",
) -> bool:
    """Barras de |gradiente| por parâmetro."""
    plt = _try_import_mpl()
    if plt is None:
        return False
    try:
        import numpy as np
        g = np.asarray(list(grad), dtype=float).reshape(-1)
        if g.size == 0:
            return False
        plt.figure(figsize=(max(8, g.size * 0.55), 4.2))
        plt.bar(range(g.size), np.abs(g))
        plt.xticks(range(len(names)), list(names), rotation=30, ha="right")
        plt.ylabel("|∂J/∂θ|")
        plt.title(str(title))
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_png, dpi=200, bbox_inches="tight")
        plt.close()
        return True
    except Exception:
        try:
            plt.close()
        except Exception:
            pass
        return False

def _best_so_far(costs):
    import numpy as _np
    costs = _np.asarray(costs, dtype=float)
    best = _np.minimum.accumulate(costs)
    improved = _np.zeros_like(costs, dtype=bool)
    if len(costs) > 0:
        improved[0] = True
        if len(costs) > 1:
            improved[1:] = best[1:] < best[:-1]
    return best, improved

def plot_convergence_best(costs: Sequence[float], out_png: str) -> bool:
    """Plota custo e melhor-até-agora (best-so-far) em escala log."""
    plt = _try_import_mpl()
    if plt is None:
        return False
    try:
        import numpy as np
        costs = np.asarray(list(costs), dtype=float)
        if costs.size == 0:
            return False
        x = np.arange(costs.size)
        best, _ = _best_so_far(costs)
        plt.figure(figsize=(8, 4.5))
        plt.plot(x, costs, "o-", linewidth=1, markersize=3, label="custo")
        plt.plot(x, best, "o-", linewidth=2, markersize=3, label="melhor-até-agora")
        plt.yscale("log")
        plt.xlabel("avaliação")
        plt.ylabel("custo (SSE)")
        plt.title("Convergência (log)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()
        return True
    except Exception:
        try:
            plt.close()
        except Exception:
            pass
        return False

def plot_params_over_time(eval_id, costs, P, names, out_png: str) -> bool:
    """Plota cada parâmetro ao longo das avaliações."""
    plt = _try_import_mpl()
    if plt is None:
        return False
    try:
        import numpy as np
        eval_id = np.asarray(eval_id, dtype=float)
        P = np.asarray(P, dtype=float)
        if P.ndim != 2 or P.shape[0] == 0:
            return False
        plt.figure(figsize=(8, 4.5))
        for j in range(P.shape[1]):
            nm = names[j] if j < len(names) and names[j] else f"p{j+1}"
            plt.plot(eval_id, P[:, j], "-", linewidth=1, label=str(nm))
        plt.xlabel("avaliação")
        plt.ylabel("valor do parâmetro")
        plt.title("Trajetória dos parâmetros")
        plt.grid(True, alpha=0.3)
        if P.shape[1] <= 12:
            plt.legend(ncol=2, fontsize=8)
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()
        return True
    except Exception:
        try:
            plt.close()
        except Exception:
            pass
        return False

def plot_param_path_2d(eval_id, costs, P, names, i1: int, i2: int, out_png: str) -> bool:
    """Trajetória 2D (parâmetro i1 vs i2). Cor = log10(custo). Círculos = melhorias best-so-far."""
    plt = _try_import_mpl()
    if plt is None:
        return False
    try:
        import numpy as np
        costs = np.asarray(costs, dtype=float)
        P = np.asarray(P, dtype=float)
        if P.ndim != 2 or P.shape[0] == 0 or P.shape[1] <= max(i1, i2):
            return False
        x = P[:, i1]
        y = P[:, i2]
        c = np.log10(np.maximum(costs, 1e-30))
        _, improved = _best_so_far(costs)
        n1 = names[i1] if i1 < len(names) and names[i1] else f"p{i1+1}"
        n2 = names[i2] if i2 < len(names) and names[i2] else f"p{i2+1}"
        plt.figure(figsize=(7.5, 6))
        sc = plt.scatter(x, y, c=c, s=28)
        plt.plot(x, y, "-", linewidth=1, alpha=0.6)
        # marca melhorias
        try:
            plt.scatter(x[improved], y[improved], s=80, facecolors="none", edgecolors="k", linewidths=1.2)
        except Exception:
            pass
        plt.xlabel(str(n1))
        plt.ylabel(str(n2))
        plt.title(f"Trajetória: {n1} vs {n2}\ncor = log10(custo); círculos = melhorias")
        cb = plt.colorbar(sc)
        cb.set_label("log10(custo)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()
        return True
    except Exception:
        try:
            plt.close()
        except Exception:
            pass
        return False

def plot_param_path_pca(costs, P, out_png: str) -> bool:
    """Projeção PCA 2D do caminho no espaço de parâmetros. Cor = log10(custo)."""
    plt = _try_import_mpl()
    if plt is None:
        return False
    try:
        import numpy as np
        costs = np.asarray(costs, dtype=float)
        P = np.asarray(P, dtype=float)
        if P.ndim != 2 or P.shape[0] == 0 or P.shape[1] < 2:
            return False
        X = P - P.mean(axis=0, keepdims=True)
        # PCA via SVD (sem sklearn)
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        Z = U[:, :2] * S[:2]
        c = np.log10(np.maximum(costs, 1e-30))
        _, improved = _best_so_far(costs)
        plt.figure(figsize=(7.5, 6))
        sc = plt.scatter(Z[:, 0], Z[:, 1], c=c, s=28)
        plt.plot(Z[:, 0], Z[:, 1], "-", linewidth=1, alpha=0.6)
        try:
            plt.scatter(Z[improved, 0], Z[improved, 1], s=80, facecolors="none", edgecolors="k", linewidths=1.2)
        except Exception:
            pass
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title("Trajetória em PCA (2D)\ncor = log10(custo); círculos = melhorias")
        cb = plt.colorbar(sc)
        cb.set_label("log10(custo)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_png, dpi=150)
        plt.close()
        return True
    except Exception:
        try:
            plt.close()
        except Exception:
            pass
        return False
