"""CPU-only freeze and explicit native binding for microarchitecture recipes."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

from amora.probes.tpu.microarch import SKUS, coverage

from .artifacts import digest, identifier
from .capabilities import device_index


_LIMITS = {"warmup": (1, 50), "samples": (30, 100), "repeats": (3, 8),
           "max_buffer_bytes": (1, 64 << 20), "seed": (0, 2**32 - 1)}
_DEFAULTS = {"device": "tpu:0", "warmup": 5, "samples": 30, "repeats": 3,
             "max_buffer_bytes": 16 << 20, "seed": 0, "max_relative_mad": 0.05,
             "effect_margin": 0.10, "equivalence_margin": 0.05, "holdout_margin": 0.10,
             "capture_trace": False}


def _object(value, required, optional=(), what="object"):
    if not isinstance(value, dict) or not set(required) <= value.keys() or set(value) - set(required) - set(optional):
        raise ValueError(f"invalid {what} fields")


def _ints(value, size, minimum, maximum, what):
    if not isinstance(value, list) or len(value) != size or any(
        type(item) is not int or not minimum <= item <= maximum for item in value
    ):
        raise ValueError(f"invalid {what}")


def _positive_margin(value, name, maximum):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= maximum:
        raise ValueError(f"invalid {name}")


def _binding(binding):
    _object(binding, ("target_digest", "runtime_digest", "inventory_sha256", "device_id", "coords", "core_on_chip"),
            what="target binding")
    for name in ("target_digest", "runtime_digest", "inventory_sha256"):
        if not isinstance(binding[name], str) or not re.fullmatch(r"[a-f0-9]{64}", binding[name]):
            raise ValueError(f"invalid {name}")
    for name in ("device_id", "core_on_chip"):
        if type(binding[name]) is not int or binding[name] < 0:
            raise ValueError(f"invalid {name}")
    coords = binding["coords"]
    if not isinstance(coords, list) or len(coords) not in (2, 3, 4):
        raise ValueError("expected explicitly mapped TPU coordinates")
    _ints(coords, len(coords), 0, 65_535, "coords")


def validate_recipe(recipe):
    _object(recipe, ("kind", "schema_version", "recipe_id", "sku", "cases"),
            (*_DEFAULTS, "target"), "microarchitecture recipe")
    if recipe["kind"] != "microarch" or type(recipe["schema_version"]) is not int or recipe["schema_version"] != 1:
        raise ValueError("expected microarch recipe schema_version 1")
    if not isinstance(recipe["recipe_id"], str):
        raise ValueError("invalid recipe_id")
    identifier(recipe["recipe_id"])
    if recipe["sku"] not in SKUS:
        raise ValueError("expected exact microarchitecture SKU")
    result = {**_DEFAULTS, **recipe}
    if not isinstance(result["device"], str):
        raise ValueError("invalid device")
    device_index(result["device"])
    if "target" in result:
        _binding(result["target"])
    if type(result["capture_trace"]) is not bool:
        raise ValueError("capture_trace must be a boolean")
    for key, (low, high) in _LIMITS.items():
        if type(result[key]) is not int or not low <= result[key] <= high:
            raise ValueError(f"invalid {key}; expected {low}..{high}")
    for key in ("effect_margin", "equivalence_margin", "holdout_margin", "max_relative_mad"):
        _positive_margin(result[key], key, 0.05 if key == "max_relative_mad" else 0.5)
    if result["equivalence_margin"] >= result["effect_margin"]:
        raise ValueError("equivalence margin must be smaller than effect margin")
    definitions = {row["finding_id"]: row for row in coverage(sku=result["sku"])["rows"]}
    if not isinstance(result["cases"], list) or not 1 <= len(result["cases"]) <= 35:
        raise ValueError("expected 1..35 microarchitecture cases")
    seen = set()
    for case in result["cases"]:
        _object(case, ("finding_id", "case"), ("tile", "groups", "holdout"), "microarchitecture case")
        name, case_id = case["finding_id"], case["case"]
        if not isinstance(name, str) or name not in definitions or not isinstance(case_id, str):
            raise ValueError("unknown finding or case")
        if case_id not in definitions[name]["cases"]:
            raise ValueError(f"case {case_id!r} is not applicable to {result['sku']} / {name}")
        key = (name, case_id)
        if key in seen:
            raise ValueError("duplicate microarchitecture case")
        seen.add(key)
        if case_id == "vpu-chain":
            _object(case, ("finding_id", "case", "tile", "groups", "holdout"), what="VPU chain")
            _ints(case["tile"], 2, 1, 512, "tile")
            _ints(case["groups"], 3, 1, 512, "groups")
            groups = case["groups"]
            holdout = case["holdout"]
            if sorted(set(groups)) != groups or type(holdout) is not int or not groups[0] < holdout < groups[-1] or holdout in groups:
                raise ValueError("expected three increasing fit groups and an interior held-out group")
            # Input and output: eight live state tiles plus two operand tiles each;
            # account conservatively for additional VMEM live state and padding.
            if math.prod(case["tile"]) * 4 * 64 > result["max_buffer_bytes"]:
                raise ValueError("VPU tile exceeds conservative live-buffer budget")
        elif case_id == "vpu-layout":
            _object(case, ("finding_id", "case", "tile"), what="VPU layout")
            _ints(case["tile"], 2, 1, 512, "tile")
            if math.prod(case["tile"]) * 4 * 64 > result["max_buffer_bytes"]:
                raise ValueError("VPU tile exceeds conservative live-buffer budget")
        elif set(case) != {"finding_id", "case"}:
            raise ValueError("no axes are implemented for this case")
    return result


def freeze_recipe(recipe):
    recipe = validate_recipe(recipe)
    selected = {(item["finding_id"], item["case"]) for item in recipe["cases"]}
    inventory = coverage(sku=recipe["sku"])
    dispositions = [
        {**row, "selected_case": case_id}
        for row in inventory["rows"]
        for case_id in row["cases"]
        if (row["finding_id"], case_id) in selected
    ]
    core = {"recipe": recipe, "design_inputs": inventory["design_inputs"], "cases": dispositions}
    return {**core, "freeze_digest": digest(core), "target_bound": "target" in recipe}


def read_recipe(path):
    record = json.loads(Path(path).read_text())
    if isinstance(record, dict) and "freeze_digest" in record:
        frozen = freeze_recipe(record.get("recipe"))
        if record != frozen:
            raise ValueError("microarchitecture freeze does not match its recipe and catalog")
        return frozen["recipe"]
    return validate_recipe(record)


def native_binding_reason(recipe, caps):
    """Return the first fail-closed native binding reason, or None."""
    if caps.get("status") != "ok":
        return next(iter(caps.get("unsupported_reasons", [])), "unsupported_runtime")
    expected = recipe["target"]
    target, runtime, device = (caps[name] for name in ("target", "runtime", "selected_device"))
    if caps["architecture"].get("observed_generation") != recipe["sku"]:
        return "target_sku_unverified"
    if (
        expected["target_digest"] != target["target_config_digest"]
        or expected["inventory_sha256"] != target.get("instance_config_sha256")
        or expected["runtime_digest"] != runtime["runtime_digest"]
        or expected["device_id"] != device["id"]
        or expected["coords"] != device.get("coords")
        or expected["core_on_chip"] != device.get("core_on_chip")
    ):
        return "target_binding_mismatch"
    if not (runtime.get("runtime_lock_sha256") and runtime.get("runtime_lock_versions_verified")):
        return "runtime_lock_unverified"
    if (target.get("process_count") != 1 or not device.get("addressable")
            or device.get("num_cores") != 1):
        return "single_tensorcore_not_verified"
    return None
