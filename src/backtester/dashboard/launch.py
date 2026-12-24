"""Starts the dashboard: ``backtester-dashboard``."""

import sys
from pathlib import Path


def main() -> int:
    try:
        from streamlit.web import cli
    except ImportError:
        print('The dashboard needs extra packages: pip install -e ".[dashboard]"')
        return 1
    app = str(Path(__file__).with_name("app.py"))
    # Only this computer can connect unless a different --server.address is given.
    defaults = [
        "--server.address=localhost",
        "--server.showEmailPrompt=false",
        "--browser.gatherUsageStats=false",
    ]
    sys.argv = ["streamlit", "run", app, *defaults, *sys.argv[1:]]
    return cli.main()


if __name__ == "__main__":
    sys.exit(main())
