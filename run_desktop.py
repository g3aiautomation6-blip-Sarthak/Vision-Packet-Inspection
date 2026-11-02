"""Previous PySide6 desktop UI, kept as a fallback:   python run_desktop.py
The default interface is the web UI (python run_platform.py). Both use the same services and workspace."""
import sys

from vision_platform.gui.app import main

if __name__ == "__main__":
    sys.exit(main())
