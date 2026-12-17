"""CPU controls for the TPU method catalog, pilot, and evidence boundaries."""
import builtins
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import pytest

from amora.backends.tpu.artifacts import file_hash, validate_manifest
from amora.backends.tpu.microarch import execute_recipe
from amora.backends.tpu.microarch_recipe import freeze_recipe, native_binding_reason, read_recipe, validate_recipe
from amora.backends.tpu.microarch_timing import paired_samples, reduce_vector
from amora.backends.tpu.microarch_trace import Event, match
from amora.backends.tpu.microarch_vector import case_points, check, inputs, kernel_program, point_id, reference
from amora.probes.tpu.microarch import METHODS, SKUS, coverage


ROOT = Path(__file__).resolve().parents[3]
PILOT = ROOT / "docs/development/tpu-microarch-vpu.json"


def test_coverage_matches_locked_design_and_has_exact_variants():
    grid = coverage()
    assert len(grid["rows"]) == 455
    assert Counter(row["sku"] for row in grid["rows"]) == dict.fromkeys(SKUS, 35)
    assert len({(row["sku"], row["finding_id"]) for row in grid["rows"]}) == 455
    assert sum(key.startswith("PV-") for key in METHODS) == 18
    assert sum(key.startswith("BB-") for key in METHODS) == 17
    for key, filename in [("findings_r3", "20261125-1426-findings-tpu-microarchitecture-by-generation.md"),
                          ("brainstorm_r4", "20261125-1341-brainstorm-tpu-microarchitecture-probing.md")]:
        path = ROOT / ".plan" / filename
        if path.is_file():
            assert file_hash(path) == grid["design_inputs"][key]
            assert set(re.findall(r"^\| `((?:PV|BB)-[A-Z-]+)` \|", path.read_text(), re.M)) == set(METHODS)
    assert not any(row["native_admission"] == "qualified" for row in grid["rows"])
    assert coverage("v1", "PV-LEGACY-TIMING")["rows"][0]["implementation"] == "source_only"
    assert coverage("v1", "BB-VPU")["rows"][0]["applicability"] == "not_applicable"
    assert coverage("tpu7x", "PV-MXU-RATE")["rows"][0]["cases"] == ["mxu-chip-peak", "mxu-ironwood-four-cycle-tile"]
    assert coverage("8i-max", "PV-CAE")["rows"][0]["applicability"] == "not_applicable"
    assert coverage("8i-max", "BB-CAE")["rows"][0]["implementation"] == "planned"


def test_alias_collisions_are_rejected():
    from amora.backends.tpu.architecture import _alias_index
    with pytest.raises(ValueError, match="alias collision"):
        _alias_index({"x": {"aliases": ["a-b"]}, "y": {"aliases": ["ab"]}}, runtime=True)


def test_recipe_freeze_is_stable_and_rejects_tampering(tmp_path):
    recipe = read_recipe(PILOT)
    frozen = freeze_recipe(recipe)
    assert frozen == freeze_recipe(dict(reversed(list(recipe.items()))))
    assert not frozen["target_bound"]
    path = tmp_path / "freeze.json"
    path.write_text(json.dumps(frozen))
    assert read_recipe(path) == recipe
    frozen["recipe"]["seed"] += 1
    path.write_text(json.dumps(frozen))
    with pytest.raises(ValueError, match="does not match"):
        read_recipe(path)


@pytest.mark.parametrize("changes,reason", [
    ({"samples": 4}, "samples"), ({"repeats": 2}, "repeats"),
    ({"sku": "v7"}, "SKU"), ({"recipe_id": "../escape"}, "identifier"),
    ({"max_buffer_bytes": 1024}, "buffer budget"), ({"capture_trace": 1}, "capture_trace"),
    ({"max_relative_mad": float("nan")}, "max_relative_mad"),
    ({"target": {"target_digest": "fake"}}, "target binding"),
    ({"equivalence_margin": .16}, "equivalence margin"), ({"batch": 8}, "fields"),
    ({"cases": [{"finding_id": "PV-CAE", "case": "cae-relative"}]}, "not applicable"),
    ({"cases": [{"finding_id": "BB-VPU", "case": "vpu-chain", "tile": [8, 128],
                 "groups": [32, 64, 128], "holdout": 64}]}, "held-out"),
])
def test_invalid_recipe_cannot_open_hardware(changes, reason):
    with pytest.raises(ValueError, match=reason):
        validate_recipe({**read_recipe(PILOT), **changes})


def test_discovery_free_commands_keep_baseline_and_block_unbound(tmp_path, monkeypatch, capsys):
    from amora.cli import main
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in ("jax", "jaxlib", "libtpu"):
            raise AssertionError("unexpected accelerator import")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    assert main(["tpu", "list"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed["probes"]) == 9 and len(listed["microarchitecture"]) == 35
    assert main(["tpu", "measure", "--recipe", str(PILOT), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["target_bound"] is False
    directory, manifest = execute_recipe(read_recipe(PILOT), tmp_path, "block-unbound")
    assert manifest["reason"] == "target_binding_required"
    assert validate_manifest(directory / "manifest.json")["status"] == "blocked"
    assert not (directory / "capabilities.json").exists()
    assert all(row["execution"] == "blocked" for row in json.loads((directory / "results.json").read_text())["rows"])
    (directory / "results.json").write_text("{}")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        validate_manifest(directory / "manifest.json")


def test_unimplemented_and_source_only_have_distinct_immutable_receipts(tmp_path):
    original = {**read_recipe(PILOT), "sku": "v4i", "cases": [
        {"finding_id": "PV-LEGACY-TIMING", "case": "legacy-timing"},
        {"finding_id": "PV-MEM-RATE", "case": "memory-rate"},
    ]}
    root, manifest = execute_recipe(original, tmp_path, "mixed")
    assert manifest["status"] == "blocked" and manifest["reason"] == "no_implemented_native_case"
    rows = json.loads((root / "results.json").read_text())["rows"]
    assert [row["verdict"] for row in rows] == ["source_only", "not_evaluated"]
    assert rows[1]["reason"] == "case_not_implemented"
    with pytest.raises(FileExistsError):
        execute_recipe(original, tmp_path, "mixed")


def test_native_binding_rejects_profile_override_and_megacore():
    expected = {"target_digest": "a" * 64, "runtime_digest": "b" * 64, "inventory_sha256": "c" * 64,
                "device_id": 2, "coords": [0, 1, 0], "core_on_chip": 1}
    recipe = {**read_recipe(PILOT), "target": expected}
    device = {"id": 2, "coords": [0, 1, 0], "core_on_chip": 1, "num_cores": 1, "addressable": True}
    caps = {"status": "ok", "target": {"target_config_digest": expected["target_digest"], "process_count": 1,
                                       "instance_config_sha256": expected["inventory_sha256"]},
            "runtime": {"runtime_digest": expected["runtime_digest"], "runtime_lock_sha256": "d" * 64,
                        "runtime_lock_versions_verified": True},
            "selected_device": device, "architecture": {"observed_generation": "tpu7x"}}
    assert native_binding_reason(recipe, caps) is None
    assert native_binding_reason(recipe, {**caps, "architecture": {}}) == "target_sku_unverified"
    assert native_binding_reason(recipe, {**caps, "selected_device": {**device, "num_cores": 2}}) == "single_tensorcore_not_verified"
    assert native_binding_reason(recipe, {**caps, "selected_device": {**device, "coords": [0, 0, 0]}}) == "target_binding_mismatch"
    assert native_binding_reason(recipe, {"status": "unsupported", "unsupported_reasons": ["resource_busy"]}) == "resource_busy"


def test_timer_pairs_every_variant_and_drains_outputs():
    calls = []
    time = iter(range(10_000))

    class Output:
        def __init__(self, name):
            self.name = name

        def block_until_ready(self):
            calls.append(self.name)

    recipe = read_recipe(PILOT)
    samples = list(paired_samples({"a": lambda: {"out": Output("a")}, "b": lambda: (Output("b"),)},
                                  recipe, clock=lambda: next(time)))
    assert len(calls) == len(samples) + 2 * recipe["warmup"]
    pairs = defaultdict(set)
    for row in samples:
        assert row["elapsed_ns"] == 1 and row["time_domain"] == "synchronized_host"
        pairs[row["block"], row["pair"]].add(row["variant"])
    assert all(variants == {"a", "b"} for variants in pairs.values())


def _samples(recipe, case):
    for block in range(recipe["repeats"]):
        for pair in range(recipe["samples"]):
            for position, point in enumerate(case_points(case)):
                mode, chains, width, n = point
                ns = 2000 + (width * n * (4 if chains == 1 else 2) if mode == "chain" else n if mode == "loop" else 0)
                yield {"block": block, "pair": pair, "position": position, "variant": point_id(point),
                       "elapsed_ns": ns, "time_domain": "synchronized_host"}


def test_reducer_fits_matched_work_and_never_claims_native_cycles():
    recipe = read_recipe(PILOT)
    case = recipe["cases"][-1]
    result = reduce_vector(case, recipe, list(_samples(recipe, case)))
    assert result["verdict"] == "program_only"
    assert result["program_plateau_bracket"] == [1, 2]
    curve = next(row for row in result["curves"] if row["mode"] == "chain" and row["chains"] == 1)
    assert curve["slope_median"] == pytest.approx(4)
    bad = [dict(row, elapsed_ns=row["elapsed_ns"] * 2) if row["variant"].endswith("-96") else row
           for row in _samples(recipe, case)]
    assert reduce_vector(case, recipe, bad)["verdict"] == "inconclusive"


def test_reducer_rejects_missing_duplicate_and_wrong_clock_samples():
    recipe = read_recipe(PILOT)
    case = recipe["cases"][-1]
    rows = list(_samples(recipe, case))
    with pytest.raises(ValueError, match="incomplete"):
        reduce_vector(case, recipe, rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        reduce_vector(case, recipe, [*rows, rows[0]])
    with pytest.raises(ValueError, match="mixed-domain"):
        reduce_vector(case, recipe, [{**rows[0], "time_domain": "device"}, *rows[1:]])


def test_trace_key_does_not_assume_shared_host_and_device_clock():
    fields = dict(run_id=1, queue_id=2, device_ordinal=0, core_type=3)
    marker = Event("amora_microarch_call", 1000, 500, {"seq": 0})
    module = Event("tpu_module", 10, 90, fields)
    host = defaultdict(list, {
        "PJRT_LoadedExecutable_Execute linkage": [Event("link", 1010, 100, {"_pt": 14, "_p": 101})],
        "PJRT_LoadedExecutable_Execute": [Event("execute", 1010, 180, {"_ct": 14, "_c": 101})],
        "DoEnqueueProgram": [Event("enqueue", 1090, 60, fields)],
    })
    key = (1, 2, 0, 3)
    completions = {key: [Event("CompleteCallbacks", 1220, 2, fields)]}
    assert match(marker, host, {key: [module]}, completions, 0) == ("matched", (key, module))
    for modules, callbacks, ordinal in [({key: [module, module]}, completions, 0),
                                         ({(1, 99, 0, 3): [module]}, completions, 0),
                                         ({key: [module]}, {}, 0), ({key: [module]}, completions, 1)]:
        assert match(marker, host, modules, callbacks, ordinal)[1] is None
    assert match(Event("idle", 1700, 100, {}), host, {key: [module]}, completions, 0)[1] is None
    host["DoEnqueueProgram"].append(Event("distractor", 1130, 10, {**fields, "run_id": 7}))
    assert match(marker, host, {key: [module]}, completions, 0)[1] is None


def test_pallas_program_oracle_in_cpu_interpretation():
    jax = pytest.importorskip("jax", minversion="0.12.0")
    np = pytest.importorskip("numpy")
    tile = (8, 128)
    stage_values = inputs(tile, 42)
    with jax.default_device(jax.devices("cpu")[0]):
        for variant in [("stage", 1, 8), ("loop", 1, 8), ("chain", 1, 8), ("chain", 8, 16)]:
            actual = kernel_program(tile, *variant, interpret=True)(np.array([3], dtype=np.int32), stage_values)
            assert check(actual, reference(stage_values, 3, *variant))["passed"]


def test_cross_generation_cpu_lowering_produces_tpu_ir_not_hardware_evidence():
    jax = pytest.importorskip("jax", minversion="0.12.0")
    tile = (8, 128)
    for kind in ("TPU7x", "TPU v6e", "TPU v5 lite"):
        mesh = jax.sharding.AbstractMesh((), (), abstract_device=jax.sharding.AbstractDevice(kind, 1, "tpu"))
        with jax.sharding.use_abstract_mesh(mesh):
            func = kernel_program(tile, "chain", 4, 8)
            traced = jax.jit(func).trace(jax.ShapeDtypeStruct((1,), "int32"),
                                         jax.ShapeDtypeStruct((11, *tile), "float32"))
            assert "stablehlo.custom_call" in traced.lower(lowering_platforms=("tpu",)).as_text()
