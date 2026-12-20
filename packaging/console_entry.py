"""Entry point of conveyor-capture.exe (console): all commands, for setup and troubleshooting."""

import sys

from conveyor_capture.cli import main

if __name__ == "__main__":
    sys.exit(main())
