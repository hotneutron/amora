#!/usr/bin/env python3
"""Reduce raw, trace-scoped microarchitecture diagnostics offline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from amora.backends.tpu.artifacts import file_hash, write_json
from amora.backends.tpu.microarch_trace import analyze_xplane


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xplane", type=Path, required=True)
    parser.add_argument("--descriptor", type=Path, required=True)
    parser.add_argument("--trace-slots", type=Path, required=True)
    parser.add_argument("--device-ordinal", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    slots = json.loads(args.trace_slots.read_text())
    if slots.get("state") != "captured_not_admitted":
        parser.error("expected a retained microarchitecture capture")
    result = analyze_xplane(args.xplane, args.descriptor, device_ordinal=args.device_ordinal,
                            call_count=slots["call_count"])
    expected = slots["slots"]
    if [row["seq"] for row in expected] != list(range(slots["call_count"])):
        parser.error("invalid slot sequence")
    for observed, planned in zip(result["calls"], expected):
        observed["variant"] = planned["variant"]
    result["inputs_sha256"] = {name: file_hash(getattr(args, name))
                                for name in ("xplane", "descriptor", "trace_slots")}
    write_json(args.output, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
