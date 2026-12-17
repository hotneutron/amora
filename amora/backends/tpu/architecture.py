"""Source-backed generation profiles, independent of a deployed TPU instance."""
from __future__ import annotations

import json
import re
from importlib.resources import files

from .artifacts import digest


def profiles():
    entries = {}
    for path in sorted(files(__package__).joinpath("profiles").iterdir(), key=lambda p: p.name):
        if path.name.endswith(".json"):
            profile = json.loads(path.read_text())
            required = {"generation", "revision", "aliases", "sources", "facts"}
            if not required <= profile.keys() or not profile["sources"]:
                raise ValueError(f"invalid architecture profile: {path.name}")
            name = profile["generation"]
            if name in entries:
                raise ValueError(f"duplicate architecture profile: {name}")
            profile["profile_digest"] = digest(profile)
            entries[name] = profile
    _alias_index(entries, runtime=False)
    _alias_index(entries, runtime=True)
    return entries


def _key(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _alias_index(catalog, *, runtime):
    index = {}
    for name, profile in catalog.items():
        display = [name, *profile["aliases"]]
        aliases = profile.get("runtime_aliases", display) if runtime else display
        for alias in aliases:
            key = _key(alias)
            if not key or (key in index and index[key] != name):
                raise ValueError(f"architecture alias collision: {alias!r}")
            index[key] = name
    return index


def resolve_profile(device_kind, requested=None, chip_version=None):
    catalog = profiles()
    aliases = _alias_index(catalog, runtime=False)
    runtime_aliases = _alias_index(catalog, runtime=True)
    observed = {runtime_aliases[_key(value)] for value in (device_kind, chip_version)
                if value is not None and _key(value) in runtime_aliases}
    if len(observed) > 1:
        raise ValueError("profile_conflict: runtime identities disagree")
    selected = aliases.get(_key(requested)) if requested else None
    if requested and selected is None:
        raise ValueError(f"unknown architecture profile: {requested}")
    if selected and observed and selected not in observed:
        raise ValueError("profile_conflict: requested profile disagrees with runtime")
    name = selected or next(iter(observed), None)
    return {"generation": name or "unknown", "profile": catalog.get(name),
            "observed_generation": next(iter(observed), None),
            "resolution": "explicit" if selected else "runtime" if name else "unresolved",
            "raw_device_kind": device_kind, "raw_chip_version": chip_version}
