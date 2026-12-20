"""Entry point of ConveyorCapture.exe (no console window): runs the capture with a tray icon.

With no command on the command line it runs `run --tray`; any command given is passed through.
"""

import sys

from conveyor_capture.cli import COMMANDS, main

if __name__ == "__main__":
    args = sys.argv[1:]
    if not any(a in COMMANDS for a in args):
        args += ["run", "--tray"]
    sys.exit(main(args))
