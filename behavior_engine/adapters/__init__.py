"""Adapters that bridge existing V5/V6 artifacts into the V2 data protocol."""
from .legacy_v6 import import_v6_outputs

__all__ = ["import_v6_outputs"]
