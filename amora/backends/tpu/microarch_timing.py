"""Interleaved host samples and a deliberately program-scoped slope reducer."""
from __future__ import annotations

from collections import defaultdict
import math
import random
from statistics import median
import time

from amora.core.statistics import summarize_samples

from .microarch_vector import CHAIN_COUNTS, GROUP_WIDTHS, case_points, point_id
from .runner import drain


TIME_DOMAIN = "synchronized_host"


def paired_samples(invocations, recipe, *, clock=time.perf_counter_ns):
    names = sorted(invocations)
    rng = random.Random(recipe["seed"])
    for _ in range(recipe["warmup"]):
        for name in names:
            drain(invocations[name]())
    for block in range(recipe["repeats"]):
        for pair in range(recipe["samples"]):
            order = names[:]
            rng.shuffle(order)
            for position, name in enumerate(order):
                start = clock()
                drain(invocations[name]())
                elapsed = clock() - start
                if elapsed <= 0:
                    raise ValueError("invalid monotonic host clock sample")
                yield {"block": block, "pair": pair, "position": position, "variant": name,
                       "elapsed_ns": elapsed, "time_domain": TIME_DOMAIN}


def line_fit(xs, ys):
    if len(xs) < 3 or len(xs) != len(ys) or len(set(xs)) < 3:
        raise ValueError("fit requires at least three distinct-work samples")
    xbar, ybar = sum(xs) / len(xs), sum(ys) / len(ys)
    spread = sum((x - xbar) ** 2 for x in xs)
    slope = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys)) / spread
    return {"intercept_ns": ybar - slope * xbar, "slope_ns": slope}


def _samples_by_point(records, expected, recipe):
    blocks = recipe["repeats"]
    count = recipe["samples"]
    by_point = defaultdict(dict)
    pairs = defaultdict(set)
    for row in records:
        block, pair, name = (row[key] for key in ("block", "pair", "variant"))
        ns = row["elapsed_ns"]
        position = row["position"]
        if (row["time_domain"] != TIME_DOMAIN or name not in expected or type(block) is not int
                or not 0 <= block < blocks or type(pair) is not int or not 0 <= pair < count
                or type(position) is not int or not 0 <= position < len(expected)
                or type(ns) not in (int, float) or not math.isfinite(ns) or ns <= 0):
            raise ValueError("invalid or mixed-domain microarchitecture sample")
        if pair in by_point[name, block] or position in pairs[block, pair]:
            raise ValueError("duplicate variant or order position in paired block")
        by_point[name, block][pair] = ns
        pairs[block, pair].add(position)
    if any(len(by_point[name, block]) != count for name in expected for block in range(blocks)):
        raise ValueError("incomplete paired microarchitecture samples")
    return {key: [series[i] for i in range(count)] for key, series in by_point.items()}


def _finite_range(values):
    return [min(values), max(values)]


def reduce_vector(case, recipe, records):
    points = case_points(case)
    samples = _samples_by_point(records, {point_id(p) for p in points}, recipe)
    stable = {}
    summary = {}
    blocks = range(recipe["repeats"])
    for point in points:
        name = point_id(point)
        block_summaries = [summarize_samples(samples[name, block]) for block in blocks]
        across = summarize_samples(b["median"] for b in block_summaries)
        stable[name] = all(b["mad"] / b["median"] <= recipe["max_relative_mad"]
                           for b in [*block_summaries, across])
        summary[name] = {"blocks": block_summaries, "across_blocks": across, "stable": stable[name]}

    curves = {}
    for mode, chains, width in sorted({row[:3] for row in points}):
        work_per_group = width if mode == "chain" else 1
        fit = []
        for block in blocks:
            observations = {n: median(samples[point_id((mode, chains, width, n)), block])
                            for n in [*case["groups"], case["holdout"]]}
            fitted = line_fit([n * work_per_group for n in case["groups"]],
                              [observations[n] for n in case["groups"]])
            holdout = observations[case["holdout"]]
            estimate = fitted["intercept_ns"] + fitted["slope_ns"] * case["holdout"] * work_per_group
            fit.append({**fitted, "relative_holdout_error": abs(estimate - holdout) / holdout})
        slopes = [item["slope_ns"] for item in fit]
        holdout_ok = all(item["relative_holdout_error"] <= recipe["holdout_margin"] for item in fit)
        curves[mode, chains, width] = {
            "mode": mode, "chains": chains, "group_width": width,
            "unit": "ns/logical_tile_update" if mode == "chain" else "ns/group_axis",
            "fits_by_block": fit, "slope_median": median(slopes), "observed_block_range": _finite_range(slopes),
            "positive_slope": min(slopes) > 0, "holdout_ok": holdout_ok,
        }
        if mode == "chain" and min(slopes) > 0:
            curves[mode, chains, width]["effective_tile_updates_per_ns"] = 1 / median(slopes)

    def ratio(numerator, denominator):
        lhs, rhs = (curves[key]["fits_by_block"] for key in (numerator, denominator))
        return [a["slope_ns"] / b["slope_ns"] for a, b in zip(lhs, rhs)]

    chain_curves = [curve for key, curve in curves.items() if key[0] == "chain"]
    eligible = all(stable.values()) and all(c["positive_slope"] and c["holdout_ok"] for c in chain_curves)
    loop_controls_ok = all(curves[m, 1, 8]["holdout_ok"] for m in ("stage", "loop"))
    equivalence = recipe["equivalence_margin"]
    width_invariant, plateau = False, None
    if eligible:
        width_invariant = all(abs(r - 1) <= equivalence for k in CHAIN_COUNTS
                              for r in ratio(("chain", k, 16), ("chain", k, 8)))
        if width_invariant and loop_controls_ok:
            for i in range(1, len(CHAIN_COUNTS) - 1):
                prev, candidate = CHAIN_COUNTS[i - 1:i + 1]
                # Require a resolved gain before the plateau and a higher corroborating point.
                gain = all(r <= 1 - recipe["effect_margin"]
                           for r in ratio(("chain", candidate, 8), ("chain", prev, 8)))
                equivalent = all(abs(r - 1) <= equivalence for k in CHAIN_COUNTS[i + 1:]
                                 for r in ratio(("chain", k, 8), ("chain", candidate, 8)))
                if gain and equivalent:
                    plateau = [prev, candidate]
                    break
    return {"time_domain": TIME_DOMAIN, "scope": "compiled_program_dispatch_to_ready",
            "fit_points": case["groups"], "holdout": case["holdout"], "summary_by_variant": summary,
            "curves": list(curves.values()), "stable_and_positive_fit": eligible,
            "loop_controls_passed": loop_controls_ok, "width_invariant": width_invariant,
            "program_plateau_bracket": plateau,
            "uncertainty": "observed range over paired block fits, not a confidence interval",
            "verdict": "program_only" if eligible and loop_controls_ok else "inconclusive"}
