# PyInstaller spec: builds dist/ConveyorCapture/ with two programs sharing one set of libraries:
#   ConveyorCapture.exe   no console, tray icon - what operators and auto-start use
#   conveyor-capture.exe  console - setup and troubleshooting commands
# Build:  pyinstaller packaging/conveyor_capture.spec --noconfirm
# -*- mode: python ; coding: utf-8 -*-

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).parent  # noqa: F821 - SPECPATH is provided by PyInstaller
sys.path.insert(0, str(ROOT / "src"))

hidden = (
    collect_submodules("conveyor_capture")
    + collect_submodules("pynput")
    + collect_submodules("pystray")
    + ["zxingcpp", "mss", "yaml"]
)
if sys.platform == "win32":
    hidden += collect_submodules("pywinauto") + collect_submodules("comtypes")
    # pynput and pystray pick their backend at run time; name the Windows ones explicitly.
    hidden += ["pynput.keyboard._win32", "pynput.mouse._win32", "pynput._util.win32", "pystray._win32"]

common = dict(
    pathex=[str(ROOT / "src")],
    hiddenimports=hidden,
    excludes=["tkinter", "matplotlib", "pytest"],
)

gui = Analysis([str(ROOT / "packaging" / "gui_entry.py")], **common)  # noqa: F821
con = Analysis([str(ROOT / "packaging" / "console_entry.py")], **common)  # noqa: F821

gui_pyz = PYZ(gui.pure)  # noqa: F821
con_pyz = PYZ(con.pure)  # noqa: F821

gui_exe = EXE(  # noqa: F821
    gui_pyz, gui.scripts, [], exclude_binaries=True, name="ConveyorCapture",
    console=False, upx=False,
)
con_exe = EXE(  # noqa: F821
    con_pyz, con.scripts, [], exclude_binaries=True, name="conveyor-capture",
    console=True, upx=False,
)

COLLECT(  # noqa: F821
    gui_exe, gui.binaries, gui.datas,
    con_exe, con.binaries, con.datas,
    name="ConveyorCapture", upx=False,
)
