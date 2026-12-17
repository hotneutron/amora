# TPU microarchitecture probes

The microarchitecture suite separates published-claim checks (`PV`) from
behavioral inference (`BB`). The [execution plan](../../.plan/20261204-1904-plan-tpu-microarchitecture-probes-all-generations.md)
and [tracker](../../.plan/trackers/20261204-1914-tpu-microarchitecture-probes.md)
record the scope and current gates. Catalog or CPU lowering coverage is not
native qualification.

## Inspect and freeze without a TPU

```bash
python -m amora tpu list
python -m amora tpu microarch-coverage
python -m amora tpu microarch-coverage --sku tpu7x --finding BB-VPU
python -m amora tpu measure --recipe docs/development/tpu-microarch-vpu.json --dry-run
```

The full coverage command returns 455 rows (35 findings × 13 exact SKUs).
Each row distinguishes applicability, implementation, and native admission.
`source_only` is not a substitute for a hardware test. `planned` means the
experiment is not implemented; it will not be dispatched. The existing
`amora tpu run --all` still runs the baseline probes only.

The pilot template covers placement, VPU layout compile legality and VPU
chain timing. It is intentionally unbound. A dry run serializes the
canonical recipe and source-design digests without opening a device. Passing
an unbound recipe without `--dry-run` writes a blocked receipt, not timing.

## Bind and run on an exclusive target

Use the [TPU backend bootstrap](tpu-backend.md#reproduce-the-runtime) and
record the target inventory independently, e.g. the configured GKE node
metadata. The inventory must identify the actual hostname, provisioned SKU
(`provisioned_sku` or the GKE TPU accelerator label), and positive
`physical_chips`. The run must use the same host-specific configuration and
approved device selection as discovery. The worker checks all visible
accelerator holders before discovery; an available SSH session does not mean
ownership is exclusive.

On the target, activate the locked environment, then use the same inventory
wrapper for discovery and execution. Bind the observed coordinates and lock
against the approved inventory; do not create a runtime override to satisfy
identity. This example uses an unmodified `tpu-microarch-vpu.json` from the
checkout and the configured `tpu-instance.json` for that exact host.

```bash
python tools/tpu/instance.py --config tpu-instance.json -- \
  -m amora tpu inspect-capabilities --device tpu:0 > capabilities.json
python - <<'PY'
import json
from pathlib import Path

recipe = json.loads(Path('docs/development/tpu-microarch-vpu.json').read_text())
caps = json.loads(Path('capabilities.json').read_text())
assert caps['status'] == 'ok', caps.get('unsupported_reasons')
assert caps['architecture']['observed_generation'] == recipe['sku']
assert caps['runtime']['runtime_lock_versions_verified']
target, device = caps['target'], caps['selected_device']
assert device['num_cores'] == 1 and device['addressable']
recipe['target'] = dict(target_digest=target['target_config_digest'],
                        runtime_digest=caps['runtime']['runtime_digest'],
                        inventory_sha256=target['instance_config_sha256'],
                        device_id=device['id'], coords=device['coords'],
                        core_on_chip=device['core_on_chip'])
with Path('microarch-bound.json').open('x') as out:
    json.dump(recipe, out, indent=2)
PY
python -m amora tpu measure --recipe microarch-bound.json --dry-run > microarch-frozen.json
python tools/tpu/instance.py --config tpu-instance.json -- \
  -m amora tpu measure --recipe microarch-frozen.json --run-id first-pilot
```

The pilot runner supports one verified TensorCore on a single host. A denied
identity, lock, inventory, core mode, or ownership gate produces a blocked
run. Use a new run ID for a retry. The current runner emits diagnostics and
returns a nonzero CLI status until native microarchitecture admission is
implemented; consult `results.json` for the distinction between a blocked
case, a failed control, and a usable but program-scoped curve.

## Read the evidence

The manifest binds `freeze.json`, `source.json`, worker output, the stage
receipts and any retained samples or compiler witnesses. `oracle-before.json`
and `oracle-after.json` cover the same executable as timing. The VPU pilot
interleaves stage-only, loop-only, and dependent/independent cases with equal
logical work within each group width, and fits the three predeclared lengths
with a held-out length. A second group width checks whether loop cadence
changes the conclusion. `host-reduction.json` reports synchronized host slopes
and observed ranges across paired blocks, not cycle counts, confidence
intervals, or instruction latency.

The optional trace is separate from host timing. `native.xplane.pb` and
`trace-slots.json` can be inspected offline using a matching XPlane
`FileDescriptorSet`, a verified device ordinal, and Python `protobuf`:

```bash
PYTHONPATH=. python tools/tpu/microarch_xplane.py \
  --xplane path/to/native.xplane.pb --descriptor path/to/xplane.pbdesc \
  --trace-slots path/to/trace-slots.json --device-ordinal 0 \
  --output path/to/offline-trace-diagnostics.json
```

Write the offline output outside the immutable run directory. The reducer
checks repeated-executable, idle, ambiguous, and mutated-key controls. It
only emits a span for launch matches with corroborating device-local bounds.
These are module diagnostics, not proof of separate host/device clocks being
aligned, op timing, or native qualification. Keep case admission gated on a
matched lowering witness, trace coverage and perturbation review, and replay.
