"""Streamlit entrypoint for the Research Copilot app."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from portfolio_research_copilot.app import run_app


if __name__ == "__main__":
    run_app()
