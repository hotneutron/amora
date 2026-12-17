"""Pinned TPU XPlane diagnostics: correlate identities, never clocks across planes."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
import time

from .runner import drain


_KEY_FIELDS = ("run_id", "queue_id", "device_ordinal", "core_type")
_HOST_NAMES = ("PJRT_LoadedExecutable_Execute linkage", "PJRT_LoadedExecutable_Execute",
               "DoEnqueueProgram", "CompleteCallbacks")


@dataclass(frozen=True)
class Event:
    name: str
    start_ps: int
    duration_ps: int
    stats: dict

    @property
    def end_ps(self):
        return self.start_ps + self.duration_ps


def contains(outer, inner):
    return outer.start_ps <= inner.start_ps <= inner.end_ps <= outer.end_ps


def execution_key(event):
    values = tuple(event.stats.get(name) for name in _KEY_FIELDS)
    return values if all(type(v) is int for v in values) else None


def match(marker, host, modules, callbacks, device_ordinal):
    links = [e for e in host[_HOST_NAMES[0]] if contains(marker, e)
             and e.stats.get("_pt") == 14 and e.stats.get("_p")]
    enqueues = [e for e in host[_HOST_NAMES[2]] if contains(marker, e)]
    if len(links) != 1 or len(enqueues) != 1:
        return "not_one_enqueue", None
    scopes = [e for e in host[_HOST_NAMES[1]] if contains(marker, e)
              and e.stats.get("_ct") == 14 and e.stats.get("_c") == links[0].stats["_p"]]
    enqueue, = enqueues
    key = execution_key(enqueue)
    if len(scopes) != 1 or not contains(scopes[0], enqueue) or key is None or key[2] != device_ordinal:
        return "enqueue_scope", None
    device = modules.get(key, ())
    completions = callbacks.get(key, ())
    if len(device) != 1 or len(completions) != 1 or completions[0].start_ps < enqueue.start_ps:
        return "device_key_missing_or_ambiguous", None
    return "matched", (key, device[0])


def _load_proto(path):
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    descriptors = descriptor_pb2.FileDescriptorSet.FromString(Path(path).read_bytes())
    pool = descriptor_pool.DescriptorPool()
    for descriptor in descriptors.file:
        pool.Add(descriptor)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("tensorflow.profiler.XSpace"))


def analyze_xplane(path, descriptor, *, device_ordinal, call_count, prefix="amora_microarch_"):
    """Accept device-local diagnostic spans only after trace-scoped control checks."""
    space = _load_proto(descriptor).FromString(Path(path).read_bytes())
    if space.errors or space.warnings:
        raise ValueError("XPlane reports collection errors or warnings")
    host, modules, callbacks = defaultdict(list), defaultdict(list), defaultdict(list)
    starts, ends = [], []
    for plane in space.planes:
        host_plane = plane.name == "/host:CPU"
        if not (host_plane or plane.name == f"/device:TPU:{device_ordinal}"):
            if plane.name.startswith("/device:TPU:") and any(
                line.name == "XLA Modules" and line.events for line in plane.lines
            ):
                raise ValueError("profile includes module execution on another TensorCore")
            continue
        for line in plane.lines:
            if not host_plane and line.name not in ("XLA Modules", "Tensor Core Sync Flag"):
                continue
            for item in line.events:
                name = plane.event_metadata[item.metadata_id].name
                if host_plane and name not in _HOST_NAMES and not name.startswith(prefix):
                    continue
                if item.WhichOneof("data") != "offset_ps":
                    continue
                stats = {}
                for stat in item.stats:
                    field = plane.stat_metadata[stat.metadata_id].name
                    value_kind = stat.WhichOneof("value")
                    if value_kind and field:
                        if field in stats and field in (*_KEY_FIELDS, "seq", "device_duration_ps", "_pt", "_p", "_ct", "_c"):
                            raise ValueError(f"ambiguous duplicate XPlane field: {field}")
                        stats[field] = getattr(stat, value_kind)
                if not host_plane:
                    stats["device_ordinal"] = device_ordinal
                # XPlane offsets are line-relative. This arithmetic does not synchronize planes.
                event = Event(name, line.timestamp_ns * 1000 + item.offset_ps, item.duration_ps, stats)
                if host_plane:
                    host[name].append(event)
                    if name == _HOST_NAMES[-1]:
                        callbacks[execution_key(event)].append(event)
                elif line.name == "XLA Modules":
                    modules[execution_key(event)].append(event)
                elif name.startswith("Set:4095 (sequencer_overlay)"):
                    starts.append(event.start_ps)
                elif name.startswith("Set:4089 (continuation_queue_completed_run_id_low)"):
                    ends.append(event.start_ps)

    calls = host[prefix + "call"]
    indices = [e.stats.get("seq") for e in calls]
    if (type(call_count) is not int or call_count < 2 or len(calls) != call_count
            or any(type(i) is not int for i in indices) or sorted(indices) != list(range(call_count))):
        raise ValueError("missing or duplicate marked calls")
    calls.sort(key=lambda event: event.stats["seq"])
    for label, count in (("idle", 0), ("ambiguous", 2)):
        negatives = host[prefix + label]
        if not negatives or any(sum(contains(marker, e) for e in host[_HOST_NAMES[2]]) != count or
                                match(marker, host, modules, callbacks, device_ordinal)[1] for marker in negatives):
            raise ValueError(f"{label} attribution control failed")
    results = [match(marker, host, modules, callbacks, device_ordinal)[1] for marker in calls]
    if not all(results) or len({result[0] for result in results if result}) != call_count:
        raise ValueError("missing, duplicate or ambiguous execution key")
    if results[0][1].name != results[1][1].name:
        raise ValueError("identical-executable control did not reproduce")
    all_modules = sorted((module for group in modules.values() for module in group), key=lambda e: e.start_ps)
    if len(all_modules) < call_count + 1:
        raise ValueError("unmarked/ambiguous module negative controls missing")
    if any(a.end_ps > b.start_ps for a, b in zip(all_modules, all_modules[1:])):
        raise ValueError("module overlap on selected trace plane")

    key, witness = results[0]
    for field in range(len(key)):
        unknown = tuple(value + 2**31 if i == field else value for i, value in enumerate(key))
        modified = {k: group for k, group in modules.items() if k != key}
        modified[unknown] = [witness]
        if match(calls[0], host, modified, callbacks, device_ordinal)[1]:
            raise ValueError("wrong-key control failed")
    if (match(calls[0], host, {**modules, key: [witness, witness]}, callbacks, device_ordinal)[1]
            or match(calls[0], host, modules, {**callbacks, key: []}, device_ordinal)[1]):
        raise ValueError("duplicate module or missing completion control failed")

    rows = []
    positions = {id(module): i for i, module in enumerate(all_modules)}
    for seq, (key, module) in enumerate(results):
        i = positions[id(module)]
        prior_end = all_modules[i - 1].end_ps if i else module.start_ps - 100_000_000
        next_start = all_modules[i + 1].start_ps if i + 1 < len(all_modules) else module.end_ps + 100_000_000
        producer = module.stats.get("device_duration_ps")
        corroborated = (module.duration_ps > 0 and type(producer) is int and producer > 0
                        and abs(producer - module.duration_ps) <= 1000
                        and any(prior_end <= s <= module.start_ps for s in starts)
                        and any(module.end_ps <= e <= next_start for e in ends))
        rows.append({"seq": seq, "key": key, "module": module.name, "corroborated": corroborated,
                     "profiled_xla_module_span_ns": module.duration_ps / 1000 if corroborated else None})
    return {"trace_scope": "TPU single-core module diagnostics, not instruction latency or native admission",
            "device_ordinal": device_ordinal, "calls": rows, "idle_negatives": len(host[prefix + "idle"]),
            "ambiguous_negatives": len(host[prefix + "ambiguous"]), "mutated_key_controls": 6}


def capture(invocations, root, *, seed):
    import jax
    from jax._src import profiler

    names = sorted(invocations)
    first = names[0]
    order = names * 3
    random.Random(seed).shuffle(order)
    slots = [first, first, *order]
    options = jax.profiler.ProfileOptions()
    options.host_tracer_level = 2
    options.python_tracer_level = 0
    options.raise_error_on_start_failure = True
    options.advanced_configuration = {"tpu_trace_mode": "TRACE_COMPUTE_AND_SYNC", "tpu_perf_counters": False}
    session = profiler._profiler.ProfilerSession(options)
    host_samples = []
    try:
        with jax.profiler.TraceAnnotation("amora_microarch_idle"):
            time.sleep(.008)
        with jax.profiler.TraceAnnotation("amora_microarch_ambiguous"):
            drain(invocations[first]())
            drain(invocations[first]())
        for i, name in enumerate(slots):
            with jax.profiler.TraceAnnotation("amora_microarch_call", seq=i):
                before = time.perf_counter_ns()
                drain(invocations[name]())
                elapsed = time.perf_counter_ns() - before
            host_samples.append({"seq": i, "variant": name, "profiled_host_elapsed_ns": elapsed})
    finally:
        data = session.stop()
        with (Path(root) / "native.xplane.pb").open("xb") as artifact:
            artifact.write(data)
    return {"state": "captured_not_admitted", "call_count": len(slots), "slots": host_samples}
