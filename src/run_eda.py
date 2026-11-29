"""EDA + gate de sanidade.

Uso:
    uv run python src/run_eda.py
"""
import matplotlib

matplotlib.use("Agg")

from projeto.config import load_config
from projeto.eda import run_eda


def main() -> None:
    cfg = load_config()
    run_eda(cfg)


if __name__ == "__main__":
    main()
