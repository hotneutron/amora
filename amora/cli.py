"""Command-line interface for AMORA."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from amora.backends.nvidia.cuda import discover_capabilities as nvidia_discover
from amora.probes.nvidia import baseline as nvidia_baseline
from amora.reports.json_report import render_report, write_report
from amora.reports.markdown_report import write_reports_from_json


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, sort_keys=True))


# --- Shared handlers (injected with a backend's discover + baseline module). ---


def _cmd_list(baseline) -> int:
    _print_json({"probes": baseline.list_probes()})
    return 0


def _cmd_capabilities(discover) -> int:
    _print_json(discover().to_dict())
    return 0


def _cmd_run_nvidia(args: argparse.Namespace) -> int:
    capabilities = nvidia_discover()
    if args.all:
        results = nvidia_baseline.run_all(capabilities)
    else:
        results = nvidia_baseline.run_probe(args.probe, capabilities)
    metadata = {"backend_capabilities": capabilities.to_dict()}
    if args.output:
        write_report(Path(args.output), results, metadata=metadata)
    else:
        _print_json(render_report(results, metadata=metadata))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    written = write_reports_from_json(
        Path(args.input),
        Path(args.out_dir),
        vendor=args.vendor,
        family=args.family,
        sku=args.sku,
    )
    print(written)
    return 0


def _environment_overrides(values: list[str]) -> dict[str, str]:
    overrides = {}
    for value in values:
        name, separator, setting = value.partition("=")
        if not separator or not name:
            raise ValueError(
                f"environment override must have NAME=VALUE form: {value!r}"
            )
        overrides[name] = setting
    return overrides


def _cmd_measure_nvidia(args: argparse.Namespace) -> int:
    from amora.backends.nvidia.mechanism_measurement import (
        execute_mechanism_recipe,
        load_mechanism_manifest,
        load_mechanism_recipe,
    )

    recipe = load_mechanism_recipe(args.recipe)
    capabilities = nvidia_discover()
    run_dir = execute_mechanism_recipe(
        recipe,
        capabilities=capabilities,
        output_root=args.out_root,
        run_id=args.run_id,
        timeout=args.timeout,
        cwd=args.cwd,
        environment_overrides=_environment_overrides(args.env),
    )
    manifest = load_mechanism_manifest(run_dir / "manifest.json")
    _print_json(
        {
            "run_dir": str(run_dir),
            "manifest": str(run_dir / "manifest.json"),
            "run_digest": manifest["run_digest"],
            "recipe_digest": manifest["recipe_digest"],
        }
    )
    return 0


def _cmd_measure_stall_cycles_nvidia(args: argparse.Namespace) -> int:
    from amora.backends.nvidia.stall_cycle_measurement import (
        execute_all_corner_campaign,
        load_all_corner_campaign,
        validate_all_corner_manifest,
    )

    campaign = load_all_corner_campaign(args.campaign)
    capabilities = nvidia_discover()
    run_dir = execute_all_corner_campaign(
        campaign,
        capabilities=capabilities,
        output_root=args.out_root,
        run_id=args.run_id,
        timeout=args.timeout,
        cwd=args.cwd,
        environment_overrides=_environment_overrides(args.env),
    )
    manifest = validate_all_corner_manifest(run_dir / "manifest.json")
    _print_json(
        {
            "run_dir": str(run_dir),
            "manifest": str(run_dir / "manifest.json"),
            "run_digest": manifest["run_digest"],
            "campaign_digest": manifest["campaign_digest"],
        }
    )
    return 0


# --- benchmark handlers ---


def _cmd_list_benchmarks(_args: argparse.Namespace) -> int:
    from amora.benchmarking.registry import list_benchmarks

    _print_json({"benchmarks": list_benchmarks()})
    return 0


def _cmd_inspect_benchmark(args: argparse.Namespace) -> int:
    from amora.benchmarking.registry import get_benchmark

    _print_json(get_benchmark(args.benchmark_id).describe())
    return 0


def _cmd_inspect_portable_v2(_args: argparse.Namespace) -> int:
    from amora.benchmarking.portable_v2.contracts import inspect

    _print_json(inspect())
    return 0


def _cmd_qualify_portable_v2(args: argparse.Namespace) -> int:
    from amora.benchmarking.portable_v2.runner import qualify

    result = qualify(args.frozen, args.out, args.backend, args.device, cases=args.case,
                     manifest_sha256=args.manifest_sha256, expected_generation=args.expected_generation,
                     timeout=args.timeout)
    _print_json(result)
    return int(result["status"] != "passed")


def _cmd_materialize_benchmark(args: argparse.Namespace) -> int:
    from amora.benchmarking.materialize import materialize_benchmark, write_manifest
    from amora.benchmarking.registry import get_benchmark

    definition = get_benchmark(args.benchmark_id)
    case_count = args.cases
    seed = args.seed
    include_kernels = None
    exclude_kernels: tuple[str, ...] = ()
    if args.preset:
        presets = getattr(definition, "presets", {})
        try:
            preset = presets[args.preset]
        except KeyError as exc:
            known = ", ".join(sorted(presets)) or "none"
            raise ValueError(
                f"unknown preset {args.preset!r} for {args.benchmark_id}; known: {known}"
            ) from exc
        if case_count is None:
            case_count = preset["case_count"]
        if seed is None:
            seed = preset["seed"]
        include_value = preset.get("include_kernels")
        if include_value:
            include_kernels = tuple(include_value)
        exclude_kernels = tuple(preset.get("exclude_kernels") or ())
    if case_count is None:
        raise ValueError("pass --cases or --preset")
    if seed is None:
        seed = 0
    target = {
        "vendor": args.vendor,
        "family": args.family,
        "hardware_sku": args.sku,
        "arch_profile": args.arch_profile,
    }
    manifest = materialize_benchmark(
        args.benchmark_id,
        target=target,
        case_count=case_count,
        seed=seed,
        include_kernels=include_kernels,
        exclude_kernels=exclude_kernels,
    )
    default_out = (
        Path("out")
        / "benchmarks"
        / manifest.benchmark_id
        / f"r{manifest.benchmark_revision}"
        / manifest.case_set_digest
        / "manifest.json"
    )
    destination = write_manifest(manifest, args.output or default_out)
    _print_json(
        {
            "manifest": str(destination),
            "benchmark_id": manifest.benchmark_id,
            "benchmark_revision": manifest.benchmark_revision,
            "case_count_materialized": manifest.materialized_case_count,
            "case_set_digest": manifest.case_set_digest,
        }
    )
    return 0


def _cmd_classify_benchmark(args: argparse.Namespace) -> int:
    from amora.backends.nvidia.benchmark import classify_case_basic
    from amora.backends.nvidia.cuda import discover_capabilities
    from amora.benchmarking.classification import classify_cases, write_classification_manifest
    from amora.benchmarking.materialize import load_manifest

    manifest = load_manifest(args.manifest)
    if args.recipe != "ncu_basic_v1":
        raise ValueError(f"unsupported classification recipe: {args.recipe}")
    cases = list(manifest.cases)
    if args.limit is not None:
        cases = cases[:args.limit]
    capabilities = discover_capabilities()
    build_root = (
        Path("out")
        / "benchmarks"
        / manifest.benchmark_id
        / f"r{manifest.benchmark_revision}"
        / manifest.case_set_digest
        / "build-cache"
    )
    classification = classify_cases(
        cases,
        case_set_digest=manifest.case_set_digest,
        target=manifest.target,
        classify_case=lambda case: classify_case_basic(
            case,
            capabilities=capabilities,
            arch=args.arch,
            build_root=build_root,
            timeout=args.timeout,
        ),
        expected_case_keys=[case.case_key for case in manifest.cases],
        recipe=args.recipe,
    )
    default_out = (
        Path("out")
        / "benchmarks"
        / manifest.benchmark_id
        / f"r{manifest.benchmark_revision}"
        / manifest.case_set_digest
        / "classification"
        / "nvidia_cuda"
        / manifest.target.get("family", "generic")
        / manifest.target.get("hardware_sku", "generic")
        / classification.classification_digest
        / "classification.json"
    )
    destination = write_classification_manifest(classification, args.output or default_out)
    counts: dict[str, int] = {}
    for result in classification.results:
        counts[result.status] = counts.get(result.status, 0) + 1
    ranks: dict[str, int] = {}
    for assignment in classification.rank_assignments.values():
        rank = assignment["size_rank"]
        ranks[rank] = ranks.get(rank, 0) + 1
    _print_json(
        {
            "classification": str(destination),
            "case_set_digest": classification.case_set_digest,
            "classification_digest": classification.classification_digest,
            "result_counts": counts,
            "rank_counts": ranks,
            "rank_boundaries": classification.rank_boundaries,
        }
    )
    return 0


def _cmd_detail_benchmark(args: argparse.Namespace) -> int:
    from amora.backends.gcom_cuda.benchmark import simulate_case_detail
    from amora.backends.gcom_cuda.gcom import discover_capabilities as gcom_discover
    from amora.backends.nvidia.benchmark_detail import collect_case_detail
    from amora.backends.nvidia.cuda import discover_capabilities as nvidia_discover
    from amora.benchmarking.detailed import (
        build_detailed_comparison,
        build_detail_run_manifest,
        load_classification_manifest,
        load_review_marker,
        review_gate_for_rank,
        select_ranked_cases,
        write_case_results,
        write_detail_run_manifest,
        write_detailed_comparison,
    )
    from amora.benchmarking.materialize import load_manifest

    manifest = load_manifest(args.manifest)
    classification = load_classification_manifest(args.classification)
    if args.benchmark_id != manifest.benchmark_id:
        raise ValueError(
            f"benchmark ID {args.benchmark_id!r} does not match manifest "
            f"{manifest.benchmark_id!r}"
        )
    review_marker = load_review_marker(args.review_marker) if args.review_marker else None
    review_gate = review_gate_for_rank(
        manifest,
        classification,
        size_rank=args.size_rank,
        review_marker=review_marker,
    )
    selected = select_ranked_cases(
        manifest,
        classification,
        size_rank=args.size_rank,
    )
    if args.limit is not None:
        selected = selected[:args.limit]
    rank_case_count = sum(
        assignment.get("size_rank") == args.size_rank
        for assignment in classification.rank_assignments.values()
    )
    run_id = args.run_id or (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:12]
    )
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
        raise ValueError("run ID must contain only letters, digits, '.', '_', or '-'")
    case_root = (
        Path("out")
        / "benchmarks"
        / manifest.benchmark_id
        / f"r{manifest.benchmark_revision}"
        / manifest.case_set_digest
    )
    run_dir = (
        case_root
        / "runs"
        / args.size_rank
        / classification.classification_digest
        / run_id
    )
    if run_dir.exists():
        raise FileExistsError(f"detail run directory already exists: {run_dir}")
    started_at = datetime.now(timezone.utc).isoformat()
    nvidia_caps = nvidia_discover()
    gcom_caps = gcom_discover(args.sku)
    hardware_results = [
        collect_case_detail(
            case,
            capabilities=nvidia_caps,
            arch=args.arch,
            build_root=case_root / "build-cache",
            timeout=args.ncu_timeout,
            size_rank=args.size_rank,
        )
        for case in selected
    ]
    simulation_results = [
        simulate_case_detail(
            case,
            capabilities=gcom_caps,
            sku=args.sku,
            out_dir=run_dir / "gcom" / case.case_key,
            trace_timeout=args.trace_timeout,
            sim_timeout=args.sim_timeout,
            omp_threads=args.omp_threads,
            size_rank=args.size_rank,
        )
        for case in selected
    ]
    hardware_path = write_case_results(hardware_results, run_dir / "hardware.jsonl")
    simulation_path = write_case_results(simulation_results, run_dir / "gcom.jsonl")
    comparison = build_detailed_comparison(
        manifest=manifest,
        classification=classification,
        size_rank=args.size_rank,
        hardware_results=hardware_results,
        simulation_results=simulation_results,
        rank_case_count=rank_case_count,
        selected_cases=selected,
        run_id=run_id,
        review_gate=review_gate,
    )
    raw_written = write_detailed_comparison(comparison, run_dir)
    completed_at = datetime.now(timezone.utc).isoformat()
    run_manifest = build_detail_run_manifest(
        manifest=manifest,
        classification=classification,
        comparison=comparison,
        hardware_results=hardware_results,
        simulation_results=simulation_results,
        hardware_path=hardware_path,
        simulation_path=simulation_path,
        comparison_path=raw_written["json"],
        review_gate=review_gate,
        started_at=started_at,
        completed_at=completed_at,
        run_options={
            "arch": args.arch,
            "gcom_sku": args.sku,
            "limit": args.limit,
            "ncu_timeout": args.ncu_timeout,
            "trace_timeout": args.trace_timeout,
            "sim_timeout": args.sim_timeout,
            "omp_threads": args.omp_threads,
        },
    )
    run_manifest_path = write_detail_run_manifest(run_manifest, run_dir / "run.json")
    default_report_out = (
        Path("reports")
        / "benchmarks"
        / manifest.benchmark_id
        / f"r{manifest.benchmark_revision}"
        / manifest.case_set_digest
        / "comparisons"
        / f"nvidia_cuda-{manifest.target.get('hardware_sku', 'generic')}__gcom_cuda-{args.sku}"
        / args.size_rank
        / comparison["comparison_digest"]
    )
    written = write_detailed_comparison(comparison, args.output or default_report_out)
    _print_json(
        {
            "run_id": run_id,
            "run_manifest": str(run_manifest_path),
            "hardware_results": str(hardware_path),
            "gcom_results": str(simulation_path),
            "raw_comparison_json": str(raw_written["json"]),
            "raw_comparison_markdown": str(raw_written["markdown"]),
            "comparison_json": str(written["json"]),
            "comparison_markdown": str(written["markdown"]),
            "comparison_digest": comparison["comparison_digest"],
            "coverage": comparison["coverage"],
        }
    )
    return 0


def _cmd_review_benchmark(args: argparse.Namespace) -> int:
    from amora.benchmarking.detailed import (
        build_review_marker,
        load_classification_manifest,
        load_detailed_comparison,
        write_review_marker,
    )
    from amora.benchmarking.materialize import load_manifest

    manifest = load_manifest(args.manifest)
    classification = load_classification_manifest(args.classification)
    if args.benchmark_id != manifest.benchmark_id:
        raise ValueError(
            f"benchmark ID {args.benchmark_id!r} does not match manifest "
            f"{manifest.benchmark_id!r}"
        )
    reviewed_at = args.reviewed_at or datetime.now(timezone.utc).isoformat()
    marker = build_review_marker(
        manifest=manifest,
        classification=classification,
        comparisons=[load_detailed_comparison(path) for path in args.comparison],
        known_failures=args.known_failure,
        semantic_decisions=args.semantic_decision,
        reviewer=args.reviewer,
        reviewed_at=reviewed_at,
    )
    default_out = (
        Path("out")
        / "benchmarks"
        / manifest.benchmark_id
        / f"r{manifest.benchmark_revision}"
        / manifest.case_set_digest
        / "reviews"
        / marker.reviewed_rank
        / classification.classification_digest
        / marker.review_marker_digest
        / "review.json"
    )
    destination = write_review_marker(marker, args.output or default_out)
    _print_json(
        {
            "review_marker": str(destination),
            "review_marker_digest": marker.review_marker_digest,
            "reviewed_rank": marker.reviewed_rank,
            "accepted_run_ids": list(marker.accepted_run_ids),
            "accepted_comparison_digests": list(marker.accepted_comparison_digests),
        }
    )
    return 0


# --- gcom_cuda handlers ---


def _cmd_run_gcom(args: argparse.Namespace) -> int:
    from amora.backends.gcom_cuda.gcom import discover_capabilities as gcom_discover
    from amora.backends.gcom_cuda.version import collect_version_metadata
    from amora.backends.gcom_cuda import config as gcfg
    from amora.probes.gcom_cuda import baseline as gcom_baseline

    capabilities = gcom_discover(args.sku)
    profile = gcfg.get_sku_profile(args.sku)
    hw_baseline = None
    if args.hw_baseline:
        from amora.backends.gcom_cuda.compare import load_backend_report

        hw_baseline = load_backend_report(args.hw_baseline)
    ctx = gcom_baseline.RunContext(sku=args.sku, hw_baseline=hw_baseline,
                                   sim_timeout=args.sim_timeout,
                                   trace_timeout=args.trace_timeout,
                                   max_workers=args.max_workers,
                                   omp_threads=args.omp_threads)
    if args.all:
        results = gcom_baseline.run_all(capabilities, ctx)
    else:
        results = gcom_baseline.run_probe(args.probe, capabilities, ctx)
    metadata = {
        "backend_capabilities": capabilities.to_dict(),
        "version": collect_version_metadata(
            profile, devices=[d.to_dict() for d in capabilities.devices]
        ),
    }
    if args.output:
        write_report(Path(args.output), results, metadata=metadata)
    else:
        _print_json(render_report(results, metadata=metadata))
    return 0


def _cmd_compare_gcom(args: argparse.Namespace) -> int:
    from amora.backends.gcom_cuda.compare import build_comparison, write_outputs

    comparison = build_comparison(args.real, args.sim)
    written = write_outputs(comparison, args.out_dir, family=args.family, sku=args.sku)
    print(json.dumps(written, indent=2))
    return 0


def _add_backend_subparser(subparsers, name: str, baseline, discover, run_func,
                           planned: tuple[str, ...]) -> tuple[
                               argparse.ArgumentParser,
                               argparse._SubParsersAction,
                               argparse.ArgumentParser,
                           ]:
    backend = subparsers.add_parser(name)
    sub = backend.add_subparsers(dest="command")

    list_parser = sub.add_parser("list")
    list_parser.set_defaults(func=lambda _a: _cmd_list(baseline))

    cap_parser = sub.add_parser("inspect-capabilities")
    cap_parser.set_defaults(func=lambda _a: _cmd_capabilities(discover))

    run_parser = sub.add_parser("run")
    target = run_parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--probe", choices=planned)
    target.add_argument("--all", action="store_true")
    run_parser.add_argument("--output")
    return backend, sub, run_parser


def _cmd_tpu(args: argparse.Namespace) -> int:
    from amora.backends.tpu.capabilities import discover_capabilities
    from amora.probes.tpu.baseline import PROBES, list_probes
    if args.command == "list":
        from amora.probes.tpu.microarch import list_methods
        _print_json({"probes": list_probes(), "microarchitecture": list_methods()})
        return 0
    if args.command == "microarch-coverage":
        from amora.probes.tpu.microarch import coverage
        _print_json(coverage(args.sku, args.finding))
        return 0
    if args.command == "inspect-capabilities":
        _print_json(discover_capabilities(args.device, args.profile, args.timeout))
        return 0
    if args.command == "report":
        from amora.backends.tpu.reporting import write_tpu_report
        from amora.backends.tpu.artifacts import validate_manifest
        manifest = Path(args.input).parent / "manifest.json"
        if manifest.exists():
            validate_manifest(manifest)
        report = json.loads(Path(args.input).read_text())
        _print_json({"report": str(write_tpu_report(report, args.out_dir,
            family=args.family, sku=args.sku, run_id=args.run_id,source_report=args.input))})
        return 0
    from amora.backends.tpu.measurement import execute_recipe, load_recipe
    if args.command == "measure":
        submitted = json.loads(args.recipe.read_text())
        candidate = submitted.get("recipe", submitted) if isinstance(submitted, dict) else submitted
        if isinstance(candidate, dict) and candidate.get("kind") == "microarch":
            from amora.backends.tpu.microarch import execute_recipe as execute_microarch
            from amora.backends.tpu.microarch_recipe import freeze_recipe, read_recipe
            if args.device is not None or args.profile is not None:
                raise ValueError("microarch target and device must be bound in the recipe, not overridden")
            recipe = read_recipe(args.recipe)
            if args.dry_run:
                _print_json(freeze_recipe(recipe))
                return 0
            directory, manifest = execute_microarch(recipe, args.out_root or "out/tpu/microarch",
                                                    args.run_id, args.timeout)
            _print_json({"run_dir": str(directory), "manifest": str(directory / "manifest.json"),
                         "status": manifest["status"], "reason": manifest.get("reason"),
                         "run_digest": manifest["run_digest"]})
            return 0 if manifest["status"] == "passed" else 1
        if args.dry_run:
            raise ValueError("--dry-run currently supports only microarch recipes")
        recipe = load_recipe(args.recipe)
        if args.device is not None:
            recipe["device"] = args.device
        if args.profile is not None:
            recipe["architecture_profile"] = args.profile
    else:
        selected = list(PROBES) if args.all else [args.probe]
        recipe = {"schema_version": 1, "recipe_id": "tpu-probes-v1",
                  "device": args.device, "architecture_profile": args.profile,
                  "cases": [{"probe_id": name} for name in selected]}
    directory, manifest = execute_recipe(recipe, args.out_root or "out/tpu", args.run_id, args.timeout)
    if getattr(args, "output", None) and (directory / "report.json").exists():
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((directory / "report.json").read_bytes())
    _print_json({"run_dir": str(directory), "manifest": str(directory / "manifest.json"),
                 "status": manifest["status"], "reason": manifest.get("reason"),
                 "run_digest": manifest["run_digest"]})
    return 0 if manifest["status"] == "passed" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="amora")
    subparsers = parser.add_subparsers(dest="backend")

    tpu_parser = subparsers.add_parser("tpu")
    tpu_sub = tpu_parser.add_subparsers(dest="command")
    tpu_list = tpu_sub.add_parser("list")
    tpu_list.set_defaults(func=_cmd_tpu)
    from amora.probes.tpu.microarch import METHODS, SKUS
    tpu_coverage = tpu_sub.add_parser("microarch-coverage")
    tpu_coverage.add_argument("--sku", choices=SKUS)
    tpu_coverage.add_argument("--finding", choices=tuple(METHODS))
    tpu_coverage.set_defaults(func=_cmd_tpu)
    tpu_caps = tpu_sub.add_parser("inspect-capabilities")
    tpu_caps.add_argument("--device", default="tpu:0")
    tpu_caps.add_argument("--profile", default=None)
    tpu_caps.add_argument("--timeout", type=float, default=120)
    tpu_caps.set_defaults(func=_cmd_tpu)
    from amora.probes.tpu.baseline import PROBES as TPU_PROBES
    tpu_run = tpu_sub.add_parser("run")
    selection = tpu_run.add_mutually_exclusive_group(required=True)
    selection.add_argument("--probe", choices=tuple(TPU_PROBES))
    selection.add_argument("--all", action="store_true")
    tpu_run.add_argument("--output")
    tpu_measure = tpu_sub.add_parser("measure")
    tpu_measure.add_argument("--recipe", type=Path, required=True)
    tpu_measure.add_argument("--dry-run", action="store_true", help="validate and freeze a microarch recipe without opening devices")
    for command in (tpu_run, tpu_measure):
        command.add_argument("--device", default="tpu:0" if command is tpu_run else None)
        command.add_argument("--profile", default=None)
        command.add_argument("--out-root")
        command.add_argument("--run-id")
        command.add_argument("--timeout", type=float, default=900)
        command.set_defaults(func=_cmd_tpu)
    tpu_report = tpu_sub.add_parser("report")
    tpu_report.add_argument("--input", required=True)
    tpu_report.add_argument("--out-dir", default="reports")
    tpu_report.add_argument("--family")
    tpu_report.add_argument("--sku")
    tpu_report.add_argument("--run-id")
    tpu_report.set_defaults(func=_cmd_tpu)

    # --- benchmarks ---
    benchmarks_parser = subparsers.add_parser("benchmarks")
    benchmarks_sub = benchmarks_parser.add_subparsers(dest="benchmark_command")
    benchmarks_list = benchmarks_sub.add_parser("list")
    benchmarks_list.set_defaults(func=_cmd_list_benchmarks)
    benchmarks_inspect = benchmarks_sub.add_parser("inspect")
    benchmarks_inspect.add_argument("benchmark_id")
    benchmarks_inspect.set_defaults(func=_cmd_inspect_benchmark)
    benchmarks_v2_inspect = benchmarks_sub.add_parser("inspect-v2")
    benchmarks_v2_inspect.set_defaults(func=_cmd_inspect_portable_v2)
    benchmarks_v2_qualify = benchmarks_sub.add_parser("qualify-v2")
    benchmarks_v2_qualify.add_argument("--frozen", type=Path, required=True)
    benchmarks_v2_qualify.add_argument("--out", type=Path, required=True)
    benchmarks_v2_qualify.add_argument("--backend", choices=("cuda_torch", "tpu_jax"), required=True)
    benchmarks_v2_qualify.add_argument("--device", required=True)
    benchmarks_v2_qualify.add_argument("--case", action="append")
    benchmarks_v2_qualify.add_argument("--manifest-sha256")
    benchmarks_v2_qualify.add_argument("--expected-generation")
    benchmarks_v2_qualify.add_argument("--timeout", type=float, default=120)
    benchmarks_v2_qualify.set_defaults(func=_cmd_qualify_portable_v2)
    benchmarks_materialize = benchmarks_sub.add_parser("materialize")
    benchmarks_materialize.add_argument("benchmark_id")
    benchmarks_materialize.add_argument("--cases", type=int, default=None)
    benchmarks_materialize.add_argument("--preset", default=None)
    benchmarks_materialize.add_argument("--seed", type=int, default=None)
    benchmarks_materialize.add_argument("--vendor", default="nvidia")
    benchmarks_materialize.add_argument("--family", default="hopper")
    benchmarks_materialize.add_argument("--sku", default="h100-80g")
    benchmarks_materialize.add_argument("--arch-profile", default="sm_90_h100")
    benchmarks_materialize.add_argument("--output", type=Path, default=None)
    benchmarks_materialize.set_defaults(func=_cmd_materialize_benchmark)
    benchmarks_classify = benchmarks_sub.add_parser("classify")
    benchmarks_classify.add_argument("benchmark_id")
    benchmarks_classify.add_argument("--manifest", type=Path, required=True)
    benchmarks_classify.add_argument("--recipe", default="ncu_basic_v1")
    benchmarks_classify.add_argument("--arch", default="sm_90")
    benchmarks_classify.add_argument("--timeout", type=int, default=600)
    benchmarks_classify.add_argument("--limit", type=int, default=None)
    benchmarks_classify.add_argument("--output", type=Path, default=None)
    benchmarks_classify.set_defaults(func=_cmd_classify_benchmark)
    benchmarks_detail = benchmarks_sub.add_parser("detail")
    benchmarks_detail.add_argument("benchmark_id")
    benchmarks_detail.add_argument("--manifest", type=Path, required=True)
    benchmarks_detail.add_argument("--classification", type=Path, required=True)
    benchmarks_detail.add_argument("--size-rank", choices=("small", "medium", "large"), required=True)
    benchmarks_detail.add_argument("--review-marker", type=Path, default=None)
    benchmarks_detail.add_argument("--run-id", default=None)
    benchmarks_detail.add_argument("--limit", type=int, default=None)
    benchmarks_detail.add_argument("--sku", default="gcom_h100")
    benchmarks_detail.add_argument("--arch", default="sm_90")
    benchmarks_detail.add_argument("--ncu-timeout", type=int, default=600)
    benchmarks_detail.add_argument("--trace-timeout", type=int, default=1800)
    benchmarks_detail.add_argument("--sim-timeout", type=int, default=1200)
    benchmarks_detail.add_argument("--omp-threads", type=int, default=None)
    benchmarks_detail.add_argument("--output", type=Path, default=None)
    benchmarks_detail.set_defaults(func=_cmd_detail_benchmark)
    benchmarks_review = benchmarks_sub.add_parser("review")
    benchmarks_review.add_argument("benchmark_id")
    benchmarks_review.add_argument("--manifest", type=Path, required=True)
    benchmarks_review.add_argument("--classification", type=Path, required=True)
    benchmarks_review.add_argument("--comparison", type=Path, action="append", required=True)
    benchmarks_review.add_argument("--known-failure", action="append", default=[])
    benchmarks_review.add_argument("--semantic-decision", action="append", default=[])
    benchmarks_review.add_argument("--reviewer", default=None)
    benchmarks_review.add_argument("--reviewed-at", default=None)
    benchmarks_review.add_argument("--output", type=Path, default=None)
    benchmarks_review.set_defaults(func=_cmd_review_benchmark)

    # --- nvidia ---
    _, nvidia_sub, nvidia_run = _add_backend_subparser(
        subparsers, "nvidia", nvidia_baseline, nvidia_discover, None,
        nvidia_baseline.PLANNED_PROBES,
    )
    nvidia_run.set_defaults(func=_cmd_run_nvidia)
    report_parser = nvidia_sub.add_parser("report")
    report_parser.add_argument("--input", required=True)
    report_parser.add_argument("--out-dir", default="reports")
    report_parser.add_argument("--vendor", default=None)
    report_parser.add_argument("--family", default=None)
    report_parser.add_argument("--sku", default=None)
    report_parser.set_defaults(func=_cmd_report)
    measure_parser = nvidia_sub.add_parser("measure")
    measure_parser.add_argument("--recipe", type=Path, required=True)
    measure_parser.add_argument("--run-id", required=True)
    measure_parser.add_argument(
        "--out-root", type=Path, default=Path("out/measurements/nvidia")
    )
    measure_parser.add_argument("--timeout", type=int, default=300)
    measure_parser.add_argument("--cwd", type=Path, default=None)
    measure_parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="target-process environment override; may be repeated",
    )
    measure_parser.set_defaults(func=_cmd_measure_nvidia)
    stall_cycles_parser = nvidia_sub.add_parser("measure-stall-cycles")
    stall_cycles_parser.add_argument("--campaign", type=Path, required=True)
    stall_cycles_parser.add_argument("--run-id", required=True)
    stall_cycles_parser.add_argument(
        "--out-root",
        type=Path,
        default=Path("out/measurements/nvidia/stall-cycles"),
    )
    stall_cycles_parser.add_argument("--timeout", type=int, default=300)
    stall_cycles_parser.add_argument("--cwd", type=Path, default=None)
    stall_cycles_parser.add_argument(
        "--env", action="append", default=[], metavar="NAME=VALUE"
    )
    stall_cycles_parser.set_defaults(func=_cmd_measure_stall_cycles_nvidia)

    # --- gcom_cuda ---
    from amora.backends.gcom_cuda.gcom import discover_capabilities as gcom_discover
    from amora.backends.gcom_cuda import config as gcfg
    from amora.probes.gcom_cuda import baseline as gcom_baseline

    _, gcom_sub, gcom_run = _add_backend_subparser(
        subparsers, "gcom_cuda", gcom_baseline, gcom_discover, None,
        gcom_baseline.PLANNED_PROBES,
    )
    gcom_run.add_argument("--sku", default=gcfg.DEFAULT_SKU, choices=sorted(gcfg.SKU_PROFILES))
    gcom_run.add_argument("--hw-baseline", default=None,
                          help="real NVIDIA report JSON (provides HW denominators)")
    gcom_run.add_argument("--sim-timeout", type=int, default=1200,
                          help="per-probe simulator wall-clock cap in seconds")
    gcom_run.add_argument("--trace-timeout", type=int, default=1800,
                          help="per-probe trace (instrumented kernel) cap in seconds")
    gcom_run.add_argument("--max-workers", type=int, default=8,
                          help="probes to simulate concurrently (GCoM is a CPU sim)")
    gcom_run.add_argument("--omp-threads", type=int, default=None,
                          help="OMP threads per sim (default: cores//workers, clamped 1..8, unpinned)")
    gcom_run.set_defaults(func=_cmd_run_gcom)

    compare_parser = gcom_sub.add_parser("compare")
    compare_parser.add_argument("--real", required=True)
    compare_parser.add_argument("--sim", required=True)
    compare_parser.add_argument("--out-dir", default="reports/gcom_cuda")
    compare_parser.add_argument("--family", default="hopper")
    compare_parser.add_argument("--sku", default=gcfg.DEFAULT_SKU)
    compare_parser.set_defaults(func=_cmd_compare_gcom)

    from amora.backends.flashgpu_sim.cli import register_backend
    register_backend(subparsers)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help(sys.stderr)
        return 2
    return int(func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
