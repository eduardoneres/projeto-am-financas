"""Pipeline principal.

Uso:
    uv run python src/main.py --stage protocol   # split salvo + auditoria anti-vazamento (Fase 3)
    uv run python src/main.py --stage models     # tuning dos modelos base e ensembles (Fase 4)
    uv run python src/main.py --stage analysis   # viés-variância, sensibilidade, hipóteses (Fase 4)
    uv run python src/main.py --stage final      # teste único, calibração, Bayes, interpretação
    uv run python src/main.py --stage all        # tudo, na ordem

Opções:
    --quick        execução de fumaça (poucas iterações) só para testar o fluxo
    --only a b     treina só esses modelos na etapa `models` (ex.: --only xgboost lightgbm)
    --force        permite reabrir o teste (etapa `final`); evite
"""
from __future__ import annotations

import argparse

from projeto.config import load_config

STAGES = ("protocol", "models", "analysis", "final", "all")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pipeline do projeto de inadimplência.")
    parser.add_argument("--stage", choices=STAGES, default="protocol")
    parser.add_argument("--quick", action="store_true", help="execução rápida de teste")
    parser.add_argument("--only", nargs="*", help="modelos a treinar na etapa models")
    parser.add_argument("--force", action="store_true", help="reabrir o teste (não recomendado)")
    args = parser.parse_args(argv)

    cfg = load_config()
    run = (args.stage,) if args.stage != "all" else ("protocol", "models", "analysis", "final")
    if "protocol" in run:
        from projeto.protocol import run_protocol
        run_protocol(cfg)
    if "models" in run:
        from projeto.train import run_models
        run_models(cfg, quick=args.quick, only=args.only)
    if "analysis" in run:
        from projeto.analysis import run_analysis
        run_analysis(cfg, quick=args.quick)
    if "final" in run:
        from projeto.final import run_final
        run_final(cfg, quick=args.quick, force=args.force)


if __name__ == "__main__":
    main()
