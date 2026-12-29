# @File    : main.py
# @Author  : BoostMetrics
# @Date    : 2026-12-29

"""Load and run full pipeline"""

from src.raw.download_data import download_raw
from src.clean.clean import main as run_clean
from src.marts.marts import main as run_marts
from src.model.train import main as run_train


def main() -> None:
    """Run the full pipeline: raw, clean, marts, then train."""
    download_raw()
    run_clean()
    run_marts()
    run_train()


if __name__ == "__main__":
    main()
