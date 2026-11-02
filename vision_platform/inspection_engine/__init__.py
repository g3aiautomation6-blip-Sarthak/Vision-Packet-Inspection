"""Inspection engine v2: ONE modular packet-inspection pipeline for a product variant.

    detection -> tracking -> recognition routing -> identity -> transfer (placement) -> cycle -> validation -> store

Selected per product variant (platform_config.yaml `inspection_engine.variants`); the legacy POC2-based live engine
stays the default until a variant is switched. See docs/INSPECTION_ENGINE_AUDIT.md.
"""
from .config import engine_config, engine_for_variant  # noqa: F401
from .contracts import Det  # noqa: F401
from .engine import InspectionEngine  # noqa: F401
