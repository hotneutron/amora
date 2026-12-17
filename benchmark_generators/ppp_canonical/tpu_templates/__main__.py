"""Inspect or prepare a canonical PPP case without the CUDA measurement path."""
from __future__ import annotations

import argparse
import json
import os

from .contracts import DEFAULT_MAX_BYTES, TEMPLATE_REVISION, Unsupported, inspect_manifest, list_templates, source_digest
from .prepare import device_target, prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list templates without loading JAX")
    for name in ("inspect", "prepare"):
        command = sub.add_parser(name)
        command.add_argument("--manifest", required=True)
        command.add_argument("--case-key", required=True)
        command.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
        if name == "prepare":
            command.add_argument("--device", required=True, help="cpu:<local-index> or tpu:<local-index>")
    args = parser.parse_args(argv)
    exit_code = 0
    try:
        if args.command == "list":
            result = {"template_revision": TEMPLATE_REVISION, "template_source_sha256": source_digest(),
                      "templates": list_templates(), "native_qualified": False}
        elif args.command == "inspect":
            result = inspect_manifest(args.manifest, args.case_key, max_bytes=args.max_bytes).describe()
        else:
            platform, _ = device_target(args.device)
            if platform == "cpu":
                os.environ["JAX_PLATFORMS"] = "cpu"
            result = prepare(args.manifest, args.case_key, device=args.device, max_bytes=args.max_bytes).metadata
    except Unsupported as error:
        result = {"status": "unsupported", "reason": error.reason, "detail": str(error)}
        exit_code = 2
    except (ValueError, KeyError, OSError, TypeError) as error:
        result = {"status": "invalid_request", "detail": str(error)}
        exit_code = 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
