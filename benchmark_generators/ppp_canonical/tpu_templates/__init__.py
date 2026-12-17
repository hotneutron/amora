"""Versioned JAX templates for AMORA's canonical PPP case sets."""

from .contracts import Unsupported, contract_for_case, inspect_manifest, list_templates
from .programs import build_program
from .prepare import prepare

__all__ = ["Unsupported", "build_program", "contract_for_case", "inspect_manifest", "list_templates", "prepare"]
