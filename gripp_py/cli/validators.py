"""Argument validation for CLI."""

from __future__ import annotations


def validate_args(args, parser) -> None:
    if args.setup_examples:
        return

    if not args.mode:
        parser.error("O argumento --mode é obrigatório, a menos que --setup-examples seja usado.")

    if args.config:
        parser.error("Carregamento de configuração JSON não implementado nesta versão CLI")

    if not args.n_params:
        parser.error("--n-params é obrigatório quando não se usa --config")
    if not args.files or len(args.files) != args.n_params:
        parser.error("Número de arquivos deve ser igual ao número de parâmetros")
    if not args.command:
        parser.error("--command é obrigatório (ex: 'python direct_model.py')")

    if args.mode == "synthetic" and not args.true_vals:
        parser.error("--true-vals é obrigatório para modo 'synthetic'")
