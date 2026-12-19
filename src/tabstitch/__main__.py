"""Launch the GUI by default, or the command line when given arguments."""

import sys


if __name__ == "__main__":
    if len(sys.argv) == 1:
        from .gui.app import main
    else:
        from .cli import main

    raise SystemExit(main())
