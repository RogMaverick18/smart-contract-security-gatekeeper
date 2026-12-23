"""Canonical Slither-to-DASP-8 detector mapping and escalation helpers.

Shared across ``run_slither_smartbugs.py``, ``run_cross_dataset_eval.py``, and
Wave 2 hybrid ML + Slither uncertainty-escalation pipelines so detector
definitions never drift.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

DASP_CLASSES: Tuple[str, ...] = (
    "Reentrancy",
    "Access_Control",
    "Arithmetic",
    "Unchecked_Low_Level_Calls",
    "Denial_of_Service",
    "Bad_Randomness",
    "Front_Running",
    "Time_Manipulation",
)

# Canonical deterministic mapping matching `results/slither_smartbugs_baseline.json`
SLITHER_TO_DASP: Dict[str, Tuple[str, ...]] = {
    "Reentrancy": (
        "reentrancy-eth",
        "reentrancy-no-eth",
        "reentrancy-benign",
        "reentrancy-events",
        "reentrancy-balance",
    ),
    "Access_Control": (
        "suicidal",
        "arbitrary-send-eth",
        "arbitrary-send-erc20",
        "arbitrary-send-erc20-permit",
        "tx-origin",
        "controlled-delegatecall",
        "protected-vars",
        "unprotected-upgrade",
    ),
    "Arithmetic": (
        "divide-before-multiply",
        "incorrect-exp",
        "incorrect-unary",
    ),
    "Unchecked_Low_Level_Calls": (
        "unchecked-lowlevel",
        "unchecked-send",
        "unchecked-transfer",
        "unused-return",
    ),
    "Denial_of_Service": (
        "calls-loop",
        "msg-value-loop",
        "delegatecall-loop",
        "locked-ether",
        "return-bomb",
        "costly-loop",
    ),
    "Bad_Randomness": (
        "weak-prng",
        "gelato-unprotected-randomness",
    ),
    "Front_Running": (),  # Slither lacks front-running / TOD detectors
    "Time_Manipulation": (
        "timestamp",
    ),
}

DETECTOR_TO_CLASS: Dict[str, str] = {
    det_id: cls_name
    for cls_name, det_list in SLITHER_TO_DASP.items()
    for det_id in det_list
}


def map_detectors_to_classes(detectors: Iterable[str]) -> List[str]:
    """Return sorted DASP-8 class names triggered by Slither detector IDs."""
    return sorted({DETECTOR_TO_CLASS[d] for d in detectors if d in DETECTOR_TO_CLASS})


def detectors_to_binary_list(
    detectors: Iterable[str],
    target_classes: Sequence[str] = DASP_CLASSES,
) -> List[int]:
    """Convert triggered Slither detector IDs into an ordered binary indicator list."""
    hit_set = set(detectors)
    return [
        1 if any(det in hit_set for det in SLITHER_TO_DASP.get(cname, ())) else 0
        for cname in target_classes
    ]


def slither_mapping_as_lists() -> Dict[str, List[str]]:
    """Return JSON-serializable `{class_name: [detector_id, ...]}` mapping."""
    return {cls_name: list(dets) for cls_name, dets in SLITHER_TO_DASP.items()}

