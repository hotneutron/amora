"""Static method coverage; no accelerator imports or device discovery."""
from __future__ import annotations

from dataclasses import dataclass

from amora.backends.tpu.architecture import profiles


INPUT_DIGESTS = {
    "findings_r3": "e4e7848b970148cc1bb642948f3b2c2143bc257c0a49c33678d9651841d1e221",
    "brainstorm_r4": "278c5d6ec6a58c9c685d264dedfadad7a116868d3922643ee5ee4d5df45cae2f",
}
SKUS = ("v1", "v2", "v3", "v4i", "v4", "v5e", "v5p", "v6e", "tpu7x", "8t", "8i", "8tx", "8i-max")
TC = SKUS[1:11]


@dataclass(frozen=True)
class Method:
    package: str
    case: str
    applicable: tuple[str, ...] = ()
    conditional: tuple[str, ...] = ()
    source_only: tuple[str, ...] = ()
    prerequisite: str = "exact target, runtime and realization witness"


METHODS = {
    "PV-PLACEMENT": Method("inventory", "placement", TC + ("8tx", "8i-max")),
    "PV-CLOCK": Method("inventory", "clock", ("v1", "v2", "v3", "v4i", "tpu7x"),
                       source_only=("v1",), prerequisite="independent clock-domain evidence"),
    "PV-ISSUE-FORMAT": Method("inventory", "issue-format", ("v2", "v3", "v4i", "tpu7x"),
                              prerequisite="native decoding or equivalent direct witness"),
    "PV-VPU-LAYOUT": Method("vector", "vpu-layout", TC, ("8tx", "8i-max"),
                            prerequisite="observed layout map for the dtype; not inferred lanes"),
    "PV-EXEC-UNITS": Method("vector", "execution-units", ("v2", "v4", "v6e", "tpu7x"),
                            prerequisite="independent engine or slot evidence"),
    "PV-MXU-GEOMETRY": Method("matrix", "mxu-geometry", TC, ("8tx", "8i-max"),
                              prerequisite="realized tiles; independent witness for physical geometry"),
    "PV-MXU-NUMERICS": Method("matrix", "mxu-precision", TC, ("8tx", "8i-max"),
                              prerequisite="SKU-specific dtype and numerical oracle"),
    "PV-MXU-RATE": Method("matrix", "mxu-chip-peak", TC),
    "PV-MXU-STATE": Method("matrix", "mxu-state", ("tpu7x", "8i"), ("8t",),
                           prerequisite="explicit ACC; 8t source entry is tentative"),
    "PV-LEGACY-TIMING": Method("inventory", "legacy-timing", ("v1", "v4i"), source_only=("v1", "v4i"),
                               prerequisite="historical ASIC and tooling or original critical-path baseline"),
    "PV-CAPACITY": Method("inventory", "memory-capacity", TC + ("8i-max",),
                          prerequisite="distinguish physical, usable and observed allocation; package SRAM ratio for 8i Max"),
    "PV-LOCAL-PATH": Method("operand", "local-path", ("v1", "v2", "v4i"), source_only=("v1",),
                            prerequisite="path/endpoint evidence; direct witness for physical width"),
    "PV-DMA-GRANULE": Method("transfer", "dma-granule", ("v4i", "tpu7x"),
                             prerequisite="explicit DMA and realized transaction witness"),
    "PV-MEM-RATE": Method("transfer", "memory-rate", TC + ("8i-max",),
                           prerequisite="attributed traffic, correct endpoints and scope"),
    "PV-SPARSE": Method("sparse", "sparse-units", ("v2", "v3", "v4", "v5p", "v6e", "tpu7x", "8t"),
                        source_only=("v2", "v3"), prerequisite="explicit SparseCore or independent physical inventory"),
    "PV-LINK-RATE": Method("fabric", "link-rate", ("v2", "v3", "v4i", "v4", "v5e", "v5p", "v6e", "tpu7x", "8t"),
                            prerequisite="verified route and matching directional denominator"),
    "PV-SWITCH-TOPOLOGY": Method("fabric", "switch-topology", ("v2", "v4", "8i"),
                                  prerequisite="router inventory, passive OCS or active Boardfly graph evidence"),
    "PV-CAE": Method("sparse", "cae-relative", ("8i",),
                     prerequisite="attributed CAE and original comparison baseline"),
    "BB-SPU": Method("vector", "spu-chain", conditional=TC + ("8tx", "8i-max"), prerequisite="retained scalar/SMEM lowering"),
    "BB-VPU": Method("vector", "vpu-chain", conditional=TC + ("8tx", "8i-max"),
                     prerequisite="one selectable TensorCore and legal Pallas vector tile"),
    "BB-XLU": Method("vector", "xlu-chain", conditional=TC, prerequisite="attributable cross-lane lowering"),
    "BB-MXU-DEPENDENCY": Method("matrix", "mxu-dependent", conditional=TC, prerequisite="explicit ACC/pop path"),
    "BB-MXU-SERVICE": Method("matrix", "mxu-service", conditional=TC, prerequisite="qualified matrix route and engine scope"),
    "BB-MIXED-ISSUE": Method("operand", "mixed-issue", conditional=TC, prerequisite="two retained attributed streams"),
    "BB-LIVE-STATE": Method("operand", "live-state", conditional=TC, prerequisite="live-state witness; explicit ACC for matrix"),
    "BB-LOCAL-ACCESS": Method("operand", "local-access", conditional=TC, prerequisite="retained SMEM/VMEM traffic"),
    "BB-HANDOFF": Method("operand", "handoff", conditional=TC, prerequisite="both route endpoints attributable"),
    "BB-LOCAL-FABRIC": Method("operand", "local-fabric", conditional=TC, prerequisite="exposed local memory route"),
    "BB-QUEUES": Method("operand", "queues", conditional=TC, prerequisite="documented bounded queue depth"),
    "BB-SYNC": Method("operand", "sync", conditional=TC, prerequisite="regular semaphore and explicit endpoints"),
    "BB-DMA": Method("transfer", "local-dma", conditional=TC, prerequisite="explicit local DMA and valid completion"),
    "BB-SPARSE": Method("sparse", "sparse-service", conditional=("v4", "v5p", "v6e", "tpu7x", "8t"),
                        prerequisite="explicit SparseCore route and destination witness"),
    "BB-CAE": Method("sparse", "cae-service", conditional=("8i", "8i-max"),
                     prerequisite="independently attributed on-package CAE"),
    "BB-LINK": Method("fabric", "link-service", conditional=TC, prerequisite="mapped peers and verified completion"),
    "BB-SWITCH": Method("fabric", "flow-interference", conditional=TC + ("8tx",),
                        prerequisite="independently verified routing and represented traffic"),
}

# Implementation is independent of architectural applicability or native admission.
IMPLEMENTED = {"placement", "vpu-layout", "vpu-chain"}


def coverage(sku=None, finding=None):
    if sku is not None and sku not in SKUS:
        raise ValueError(f"unknown microarchitecture SKU: {sku}")
    if finding is not None and finding not in METHODS:
        raise ValueError(f"unknown TPU finding: {finding}")
    catalog = profiles()
    if set(catalog) != set(SKUS):
        raise ValueError("TPU catalog and microarchitecture coverage disagree")
    rows = []
    for target in (SKUS if sku is None else (sku,)):
        for name, method in METHODS.items():
            if finding is not None and finding != name:
                continue
            applies = target in method.applicable or target in method.conditional
            applicable = "conditional" if target in method.conditional else "applicable" if applies else "not_applicable"
            cases = [method.case] if applies else []
            if name == "PV-MXU-RATE" and target == "tpu7x":
                cases.append("mxu-ironwood-four-cycle-tile")
            if name == "PV-CAPACITY" and target == "8i-max":
                cases = ["package-sram-ratio"]
            if name == "PV-MEM-RATE" and target == "8i-max":
                cases = ["package-hbm-bandwidth-ratio"]
            if name == "PV-PLACEMENT" and target in ("8tx", "8i-max"):
                cases.append("package-runtime-map")
            source_only = target in method.source_only
            rows.append({
                "sku": target, "finding_id": name, "package": method.package,
                "applicability": applicable, "cases": cases,
                "implementation": "not_applicable" if not applies else "source_only" if source_only
                else "implemented" if method.case in IMPLEMENTED else "planned",
                "native_admission": "not_evaluated" if applies else "not_applicable",
                "reason": method.prerequisite if applies else "outside documented SKU or method scope",
                "profile_digest": catalog[target]["profile_digest"],
            })
    return {"schema_version": 1, "design_inputs": INPUT_DIGESTS.copy(), "rows": rows}


def list_methods():
    return [{"finding_id": name, "package": method.package, "case": method.case,
             "implementation": "implemented" if method.case in IMPLEMENTED else "planned"}
            for name, method in METHODS.items()]
