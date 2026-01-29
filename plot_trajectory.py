# -*- coding: utf-8 -*-
"""
plot_trajectory.py

Gera gráficos de estudo a partir de um arquivo cost_history_*.csv do GRIPP.

Uso:
  python plot_trajectory.py cost_history_YYYYMMDD_HHMMSS.csv --p1 A --p2 B

Saídas (na mesma pasta do CSV):
  - plot_convergence_best.png
  - plot_params_over_time.png
  - plot_path_<p1>_vs_<p2>.png
  - plot_path_pca.png (se >=3 parâmetros)
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt


def _best_so_far(costs: np.ndarray):
    best = np.minimum.accumulate(costs)
    improved = np.zeros_like(costs, dtype=bool)
    if costs.size:
        improved[0] = True
        if costs.size > 1:
            improved[1:] = best[1:] < best[:-1]
    return best, improved


def load_cost_history(csv_path: Path):
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        rows = list(r)
        fields = list(r.fieldnames or [])

    if not rows:
        raise RuntimeError(f"CSV vazio: {csv_path}")

    param_cols = [k for k in fields if k not in ("eval_id", "cost")]
    eval_id = []
    costs = []
    P = []

    for row in rows:
        c = row.get("cost", "")
        if c is None or str(c).strip() == "":
            continue
        costs.append(float(c))
        try:
            eval_id.append(int(float(row.get("eval_id", ""))))
        except Exception:
            eval_id.append(len(costs)-1)
        if param_cols:
            P.append([float(row.get(k, "nan")) for k in param_cols])

    return np.asarray(eval_id, dtype=float), np.asarray(costs, dtype=float), np.asarray(P, dtype=float), param_cols


def plot_convergence_best(eval_id, costs, out_png: Path):
    best, _ = _best_so_far(costs)
    plt.figure(figsize=(8, 4.5))
    plt.plot(eval_id, costs, "o-", linewidth=1, markersize=3, label="custo")
    plt.plot(eval_id, best, "o-", linewidth=2, markersize=3, label="melhor-até-agora")
    plt.yscale("log")
    plt.xlabel("avaliação")
    plt.ylabel("custo (SSE)")
    plt.title("Convergência (log)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()


def plot_params_over_time(eval_id, P, names, out_png: Path):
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
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()


def plot_path_2d(costs, P, names, p1, p2, out_png: Path):
    i1 = names.index(p1)
    i2 = names.index(p2)
    x = P[:, i1]
    y = P[:, i2]
    c = np.log10(np.maximum(costs, 1e-30))
    _, improved = _best_so_far(costs)

    plt.figure(figsize=(7.5, 6))
    sc = plt.scatter(x, y, c=c, s=28)
    plt.plot(x, y, "-", linewidth=1, alpha=0.6)
    plt.scatter(x[improved], y[improved], s=80, facecolors="none", edgecolors="k", linewidths=1.2)
    plt.xlabel(p1)
    plt.ylabel(p2)
    plt.title(f"Trajetória: {p1} vs {p2}\ncor = log10(custo); círculos = melhorias")
    cb = plt.colorbar(sc)
    cb.set_label("log10(custo)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()


def plot_path_pca(costs, P, out_png: Path):
    X = P - P.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    Z = U[:, :2] * S[:2]
    c = np.log10(np.maximum(costs, 1e-30))
    _, improved = _best_so_far(costs)

    plt.figure(figsize=(7.5, 6))
    sc = plt.scatter(Z[:, 0], Z[:, 1], c=c, s=28)
    plt.plot(Z[:, 0], Z[:, 1], "-", linewidth=1, alpha=0.6)
    plt.scatter(Z[improved, 0], Z[improved, 1], s=80, facecolors="none", edgecolors="k", linewidths=1.2)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Trajetória em PCA (2D)\ncor = log10(custo); círculos = melhorias")
    cb = plt.colorbar(sc)
    cb.set_label("log10(custo)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="cost_history_*.csv")
    ap.add_argument("--p1", default=None, help="nome do parâmetro 1 (coluna do CSV)")
    ap.add_argument("--p2", default=None, help="nome do parâmetro 2 (coluna do CSV)")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    eval_id, costs, P, names = load_cost_history(csv_path)

    out_dir = csv_path.parent

    plot_convergence_best(eval_id, costs, out_dir / "plot_convergence_best.png")
    if P.size and P.shape[1] >= 1:
        plot_params_over_time(eval_id, P, names, out_dir / "plot_params_over_time.png")

    if names and len(names) >= 2:
        p1 = args.p1 or names[0]
        p2 = args.p2 or names[1]
        def _safe(n: str) -> str:
            n = re.sub(r"[^0-9A-Za-z_\-]+", "_", str(n))
            return n.strip("_") or "p"
        plot_path_2d(costs, P, names, p1, p2, out_dir / f"plot_path_{_safe(p1)}_vs_{_safe(p2)}.png")

    if P.size and P.shape[1] >= 3:
        plot_path_pca(costs, P, out_dir / "plot_path_pca.png")

    print("OK: plots gerados em", out_dir)
