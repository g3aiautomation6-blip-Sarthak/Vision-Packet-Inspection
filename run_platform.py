"""Start the Industrial Vision Platform (web UI, default):   python run_platform.py   -> http://127.0.0.1:7880
Options: --port N, --no-browser.  The previous PySide6 desktop UI remains available: python run_desktop.py"""
import sys

from run_web import main

if __name__ == "__main__":
    sys.exit(main())
