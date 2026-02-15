"""CLI entry point for gripp_py."""

from __future__ import annotations

from .args import build_parser
from .config_builder import create_config_from_args
from .handlers import (
    finalize_run,
    parse_solver_config,
    run_cost,
    run_inverse_problem,
    run_sensitivity,
    run_synthetic,
    setup_examples,
)
from .validators import validate_args


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    validate_args(args, parser)

    if args.setup_examples:
        setup_examples()
        return

    config, _param_list = create_config_from_args(args)
    init_vals = [float(x) for x in args.init_vals]

    try:
        if args.mode == "synthetic":
            true_vals = [float(x) for x in args.true_vals]
            run_synthetic(config, true_vals, args.sigma)
        elif args.mode == "cost":
            run_cost(config, init_vals)
        elif args.mode == "sensitivity":
            run_sensitivity(config, init_vals)
        elif args.mode == "inverse":
            solver_config = parse_solver_config(args.solver_config)
            run_inverse_problem(config, init_vals, args.solver, solver_config)
    finally:
        finalize_run(config)
