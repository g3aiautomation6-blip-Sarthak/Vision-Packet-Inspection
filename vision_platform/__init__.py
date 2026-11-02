"""Dynamic Industrial Vision Platform - POC phase 1.

Layers (the GUI only talks to `services`):
    gui/        PySide6 application shell and pages
    services/   catalog, datasets, models, training, evaluation, inspection, workflow status
    storage     file-based, versioned JSON storage + audit log (no database)
    engine      bridge to the existing POC2 engine (try-packet/packet_vision), imported unchanged
"""
__version__ = "0.1.0"
