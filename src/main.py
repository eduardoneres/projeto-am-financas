"""Pipeline principal.

Uso:
    uv run python src/main.py --stage protocol

Etapas previstas:
  1. protocol  -> split salvo + auditoria anti-vazamento (Fase 3)
  2. models    -> tuning dos modelos base e ensembles (Fase 4)
  3. final     -> teste único, calibração e interpretabilidade (Fases 5-6)
"""
from __future__ import annotations

import argparse

from projeto.config import load_config
from projeto.protocol import run_protocol

STAGES = ("protocol",)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline do projeto de inadimplência.")
    parser.add_argument(
        "--stage",
        choices=STAGES,
        default="protocol",
        help="Etapa a executar (padrão: protocol).",
    )
    args = parser.parse_args(argv)

    cfg = load_config()
    if args.stage == "protocol":
        run_protocol(cfg)


if __name__ == "__main__":
    main()
