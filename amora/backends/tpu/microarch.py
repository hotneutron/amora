"""Run the gated microarchitecture pilot without changing baseline campaigns."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
from uuid import uuid4

from amora.schemas.evidence import EvidenceTier, FitStatus, UncertaintyCategory
from amora.schemas.results import (BackendInterpretation, LaunchDescriptor, NormalizedMeasurement,
                                   ProbeIdentity, ProbeResult, RawObservation, ToolContext)

from .artifacts import file_hash, finish_manifest, identifier, stamp, write_json
from .microarch_recipe import freeze_recipe, native_binding_reason


def _result(row, caps):
    tier = EvidenceTier.UNSUPPORTED
    fit = FitStatus.UNSUPPORTED
    measurement, unit = None, None
    if row["verdict"] in ("source_only", "metadata_only"):
        tier = EvidenceTier.PUBLISHED_FACT if row["verdict"] == "source_only" else EvidenceTier.DIRECT_METADATA
    elif row["verdict"] == "program_only":
        tier, fit = EvidenceTier.TIMING_DIRECT, FitStatus.BEHAVIORAL_ONLY
        measurement = row["reduction"]["curves"]
        unit = "see_per_curve_units"
    reason = row.get("reason")
    return ProbeResult(
        identity=ProbeIdentity(probe_id=row["finding_id"], backend="tpu_jax", family="microarch"),
        tool_context=ToolContext(device=caps.get("selected_device", {}), tools=caps.get("runtime", {})),
        launch=LaunchDescriptor(mode=row["case"], extras={"case": row["case"], "sku": row["sku"]}),
        raw_observation=RawObservation(tier, values=row, unsupported_reason=reason),
        normalized_measurement=NormalizedMeasurement(
            row["finding_id"], measurement, unit, fit,
            UncertaintyCategory.BEHAVIORAL_CLASS if fit == FitStatus.BEHAVIORAL_ONLY else UncertaintyCategory.INDETERMINATE,
        ),
        backend_interpretation=BackendInterpretation(row["finding_id"], interpretation={
            "verdict": row["verdict"], "applicability": row["applicability"],
            "execution": row["execution"], "native_admission": row["native_admission"],
        }, downgrade_reason=reason),
    ).to_dict()


def _deny(row, reason):
    return {**row, "execution": "blocked", "verdict": "not_evaluated", "reason": reason}


def _save_summary(root, frozen, rows, caps, status, reason=None):
    summary = {"schema_version": 1, "kind": "tpu_microarch", "status": status, "reason": reason,
               "freeze_digest": frozen["freeze_digest"], "rows": rows,
               "target_config_digest": caps.get("target", {}).get("target_config_digest"),
               "runtime_digest": caps.get("runtime", {}).get("runtime_digest"),
               "native_admission": "not_evaluated" if not caps else "not_qualified"}
    write_json(root / "results.json", summary)
    # Leave ordinary TPU report and curated gate unchanged. This is diagnostic evidence.
    write_json(root / "report.json", {"schema_version": 1, "kind": "tpu_microarch",
               "metadata": {"qualification": {"status": "inconclusive"}, **summary},
               "results": [_result(row, caps) for row in rows]})
    return {key: summary[key] for key in ("status", "reason", "native_admission", "target_config_digest", "runtime_digest")}


def execute_recipe(recipe, out_root="out/tpu/microarch", run_id=None, timeout=900):
    from .measurement import source_identity
    from .worker import run_worker

    frozen = freeze_recipe(recipe)
    recipe = frozen["recipe"]
    run_id = identifier(run_id or ("run-" + uuid4().hex))
    root = Path(out_root) / recipe["recipe_id"] / frozen["freeze_digest"] / run_id
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "freeze.json", frozen)
    write_json(root / "source.json", source_identity())
    for filename in ("runtime-lock.txt", "wheel-manifest.json"):
        path = Path(filename)
        if path.is_file() and frozen["target_bound"]:
            (root / filename).write_bytes(path.read_bytes())
    if not frozen["target_bound"] or not any(row["implementation"] == "implemented" for row in frozen["cases"]):
        result = execute_in_process(recipe, root)
    else:
        result = run_worker("measure_microarch", {"recipe": recipe, "root": str(root.resolve())}, timeout)
        if not (root / "results.json").exists():
            reason = result.get("reason", "worker_failed")
            rows = [_deny(_base_row(row), reason) for row in frozen["cases"]]
            _save_summary(root, frozen, rows, {}, "failed", reason)
    write_json(root / "worker.json", result)
    return root, finish_manifest(root, {"backend": "tpu_jax", "kind": "tpu_microarch", "run_id": run_id,
                                       "freeze_digest": frozen["freeze_digest"], "completed_at": stamp(), **result})


def _base_row(row):
    return {key: row[key] for key in ("finding_id", "sku", "applicability", "implementation", "native_admission")} | {
        "case": row["selected_case"], "execution": "not_started", "verdict": "not_evaluated"}


def _inventory_reason(recipe):
    from .architecture import resolve_profile

    path = os.environ.get("AMORA_TPU_INSTANCE_CONFIG")
    if not path or not Path(path).is_file() or file_hash(Path(path)) != recipe["target"]["inventory_sha256"]:
        return "provisioned_inventory_missing_or_mismatched"
    try:
        inventory = json.loads(Path(path).read_text())
        provisioned = inventory.get("provisioned_sku") or inventory.get("node_labels", {}).get(
            "cloud.google.com/gke-tpu-accelerator")
        claimed = resolve_profile(provisioned, requested=provisioned)["generation"] if provisioned else "unknown"
        if (inventory.get("hostname") != socket.gethostname() or claimed != recipe["sku"]
                or type(inventory.get("physical_chips")) is not int or inventory["physical_chips"] < 1):
            return "provisioned_identity_unverified"
    except (AttributeError, ValueError):
        return "provisioned_identity_unverified"
    return None


def execute_in_process(recipe, root):
    root = Path(root)
    frozen = freeze_recipe(recipe)
    recipe = frozen["recipe"]
    cases = {(c["finding_id"], c["case"]): c for c in recipe["cases"]}
    rows = [_base_row(row) for row in frozen["cases"]]
    runnable = []
    for row in rows:
        if row["implementation"] == "source_only":
            row.update(verdict="source_only", reason="legacy_or_physical_evidence_required")
        elif row["implementation"] != "implemented" or row["case"] == "package-runtime-map":
            row.update(reason="case_not_implemented")
        else:
            runnable.append(row)
    caps = {}
    reason = None
    if not runnable:
        reason = "no_implemented_native_case"
    elif not frozen["target_bound"]:
        reason = "target_binding_required"
    else:
        reason = _inventory_reason(recipe)
        if reason is None:
            from .capabilities import discover_in_process
            from .compatibility import runtime_identity
            runtime = runtime_identity()
            if runtime["runtime_digest"] != recipe["target"]["runtime_digest"] or not runtime["runtime_lock_versions_verified"]:
                reason = "runtime_lock_unverified_or_mismatched"
            else:
                inventory = json.loads(Path(os.environ["AMORA_TPU_INSTANCE_CONFIG"]).read_text())
                write_json(root / "inventory.json", {key: inventory[key] for key in (
                    "hostname", "provisioned_sku", "node_labels", "physical_chips", "source") if key in inventory})
                caps = discover_in_process(recipe["device"])
                reason = native_binding_reason(recipe, caps)
                write_json(root / "capabilities.json", caps)
    write_json(root / "pre.json", {"status": "blocked" if reason else "passed", "reason": reason,
                                 "target_bound": frozen["target_bound"], "freeze_digest": frozen["freeze_digest"]})
    if reason:
        for row in runnable:
            row.update(_deny(row, reason))
        return _save_summary(root, frozen, rows, caps, "blocked", reason)

    import jax
    from .capabilities import device_index
    from .ownership import snapshot

    device = jax.local_devices(backend="tpu")[device_index(recipe["device"])]
    for row in runnable:
        definition = cases[row["finding_id"], row["case"]]
        case_root = root / "cases" / row["finding_id"] / row["case"]
        try:
            result = (_placement(device, caps) if row["case"] == "placement"
                      else _vector(definition, recipe, device, case_root))
            row.update(result)
        except (ImportError, AttributeError, NotImplementedError) as error:
            row.update(execution="blocked", verdict="not_evaluated", reason=f"no_route: {error}")
        except Exception as error:
            row.update(execution="failed", verdict="inconclusive", reason=f"{type(error).__name__}: {error}")
        write_json(case_root / "case.json", row)
    ownership = snapshot(exclude_pids=(os.getpid(),))
    write_json(root / "ownership-final.json", ownership)
    write_json(root / "control.json", {"cases": [{"finding_id": row["finding_id"], "case": row["case"],
                                                    "execution": row["execution"], "reason": row.get("reason")}
                                                   for row in rows]})
    if ownership["state"] != "exclusive":
        for row in runnable:
            row.update(execution="failed", verdict="inconclusive", reason="ownership_final_unverified")
        return _save_summary(root, frozen, rows, caps, "failed", "ownership_final_unverified")
    status = "failed" if any(row["execution"] == "failed" for row in rows) else "inconclusive"
    return _save_summary(root, frozen, rows, caps, status)


def _placement(device, caps):
    import jax
    import numpy as np

    token = np.asarray([device.id], dtype=np.int32)
    actual = jax.jit(lambda x: x + np.int32(1))(jax.device_put(token, device))
    passed = actual.devices() == {device} and np.array_equal(np.asarray(actual), token + 1)
    return {"execution": "passed" if passed else "failed", "verdict": "metadata_only" if passed else "inconclusive",
            "reason": "witness_covers_selected_logical_device_only" if passed else "placement_sentinel_failed",
            "selected_device": caps["selected_device"], "placement_sentinel_passed": bool(passed)}


def _vector(case, recipe, device, root):
    import jax
    import numpy as np

    from .compiler import compile_program
    from .microarch_timing import paired_samples, reduce_vector
    from .microarch_vector import case_points, check, input_digest, inputs, kernel_program, point_id, reference
    from .runner import drain

    tile = tuple(case["tile"])
    host_values = inputs(tile, recipe["seed"])
    device_values = jax.device_put(host_values, device)
    drain(device_values)
    programs, args_by_count, invocations, expected = {}, {}, {}, {}
    oracle = {}
    for mode, chains, width, n in case_points(case):
        variant = (mode, chains, width)
        key = point_id((mode, chains, width, n))
        if n not in args_by_count:
            args_by_count[n] = jax.device_put(np.asarray([n], dtype=np.int32), device)
            drain(args_by_count[n])
        args = (args_by_count[n], device_values)
        if variant not in programs:
            function = kernel_program(tile, *variant)
            ir = root / "compiler" / point_id((*variant, 0))
            executable, metadata = compile_program(function, args, ir)
            programs[variant] = executable
            metadata["native_executable_sha256"] = "not_available"
            (ir / "jaxpr.txt").write_text(str(jax.make_jaxpr(function)(*args)))
            write_json(ir / "witness.json", {"compiler_artifacts": metadata["compiler_artifacts"],
                      "native_executable_sha256": metadata["native_executable_sha256"],
                      "input_sha256": input_digest(host_values), "tile": list(tile),
                      "jit_ir_scope": "not_native_disassembly", "mode": mode, "chains": chains, "group_width": width,
                      "requested_updates_per_group": width if mode == "chain" else 0})
        executable = programs[variant]
        invocations[key] = lambda exe=executable, args=args: exe(*args)
        expected[key] = reference(host_values, n, mode, chains, width)
        oracle[key] = check(invocations[key](), expected[key], device)
    # A second set and non-even trip count catches stale/fixed loop inputs.
    alternative = inputs(tile, recipe["seed"] ^ 0xA0A0A0A0)
    new_args = (jax.device_put(np.asarray([3], dtype=np.int32), device), jax.device_put(alternative, device))
    for (mode, chains, width), executable in programs.items():
        oracle[point_id((mode, chains, width, 0)) + "-alternate"] = check(
            executable(*new_args), reference(alternative, 3, mode, chains, width), device)
    write_json(root / "oracle-before.json", oracle)
    if not all(row["passed"] for row in oracle.values()):
        return {"execution": "failed", "verdict": "inconclusive", "reason": "numerical_or_placement_control_failed"}
    if case["case"] == "vpu-layout":
        return {"execution": "passed", "verdict": "metadata_only", "layout_shape": list(tile), "dtype": "float32",
                "reason": "compile_legality_only_no_independent_realized_layout_witness"}

    records = []
    with (root / "samples.jsonl").open("x") as output:
        for record in paired_samples(invocations, recipe):
            records.append(record)
            output.write(json.dumps(record, sort_keys=True) + "\n")
    trace = {"state": "not_requested"}
    if recipe["capture_trace"]:
        from .microarch_trace import capture
        try:
            trace = capture(invocations, root, seed=recipe["seed"])
        except (ImportError, AttributeError, RuntimeError, ValueError) as error:
            trace = {"state": "unavailable", "reason": str(error)}
        write_json(root / "trace-slots.json", trace)
    after = {key: check(invocations[key](), expected[key], device) for key in invocations}
    write_json(root / "oracle-after.json", after)
    if not all(row["passed"] for row in after.values()):
        return {"execution": "failed", "verdict": "inconclusive", "reason": "post_timing_control_failed"}
    reduction = reduce_vector(case, recipe, records)
    write_json(root / "host-reduction.json", reduction)
    return {"execution": "passed", "verdict": reduction["verdict"], "reduction": reduction,
            "reason": "program_scope_only_no_qualified_device_or_instruction_attribution"}
