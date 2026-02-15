"""Handlers for CLI operations."""

from .cost import run_cost
from .examples import setup_examples
from .inverse import run_inverse_problem
from .sensitivity import run_sensitivity
from .synthetic import run_synthetic
from .utils import finalize_run, parse_solver_config

__all__ = [
    "run_cost",
    "run_sensitivity",
    "run_synthetic",
    "run_inverse_problem",
    "setup_examples",
    "parse_solver_config",
    "finalize_run",
]
