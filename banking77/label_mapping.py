"""Label encodings and synthetic business-rule remaps for Round 23."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def round_half_up(value: float) -> int:
    return int(np.floor(value + 0.5))


@dataclass(frozen=True)
class LabelView:
    names: tuple[str, ...]
    codes: tuple[str, ...]
    name_to_id: dict[str, int]
    code_to_id: dict[str, int]
    seed: int

    def display(self, label_id: int, mode: str) -> str:
        if mode == "natural":
            return self.names[int(label_id)]
        if mode == "opaque":
            return self.codes[int(label_id)]
        raise ValueError(mode)

    def texts(self, mode: str) -> tuple[str, ...]:
        if mode == "natural":
            return self.names
        if mode == "opaque":
            return self.codes
        raise ValueError(mode)

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "names": list(self.names),
            "codes": list(self.codes),
            "name_to_id": self.name_to_id,
            "code_to_id": self.code_to_id,
        }


def build_label_view(label_names: list[str], seed: int) -> LabelView:
    codes = tuple(f"CODE_{index:02d}" for index in range(len(label_names)))
    # Shuffle code assignment with a fixed seed so codes are opaque but reproducible.
    order = np.random.default_rng(seed).permutation(len(label_names))
    assigned = [""] * len(label_names)
    for code_index, label_id in enumerate(order):
        assigned[int(label_id)] = codes[code_index]
    assigned_t = tuple(assigned)
    if len(set(assigned_t)) != len(assigned_t):
        raise ValueError("Opaque codes must be unique.")
    return LabelView(
        names=tuple(label_names),
        codes=assigned_t,
        name_to_id={name: index for index, name in enumerate(label_names)},
        code_to_id={code: index for index, code in enumerate(assigned_t)},
        seed=seed,
    )


def business_rule_remap(
    n_classes: int,
    fraction: float,
    seed: int,
) -> dict:
    """Synthetic controlled remapping of a fraction of classes.

    Public/old uses identity. Private/new and evaluation use `new_from_old`.
    A cycle remap is used so odd change counts remain feasible.
    """
    if n_classes < 2:
        raise ValueError("Need at least two classes for a rule update.")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1].")
    change = max(1, round_half_up(n_classes * fraction))
    change = min(change, n_classes)
    rng = np.random.default_rng(seed + int(round(1000 * fraction)))
    chosen = [int(x) for x in rng.choice(n_classes, change, replace=False)]
    new_from_old = list(range(n_classes))
    if change == 1:
        source = chosen[0]
        target = int((source + 1 + int(rng.integers(0, n_classes - 1))) % n_classes)
        if target == source:
            target = (source + 1) % n_classes
        new_from_old[source] = target
        kind = "single_class_remap"
    else:
        rotated = chosen[1:] + chosen[:1]
        for source, target in zip(chosen, rotated):
            new_from_old[source] = target
        kind = "cycle_remap"
    old_from_new = list(range(n_classes))
    # Inverse is recorded only for bijective maps; cycle remaps of a subset
    # are bijective on the full label set only if unused labels stay put and
    # targets stay inside the chosen set. Cycle remap satisfies that.
    inverse = [0] * n_classes
    for old, new in enumerate(new_from_old):
        inverse[new] = old
    old_from_new = inverse
    actual = sum(int(a != b) for a, b in enumerate(new_from_old)) / max(n_classes, 1)
    return {
        "requested_fraction": float(fraction),
        "actual_fraction_changed": float(actual),
        "n_classes_changed": int(sum(int(a != b) for a, b in enumerate(new_from_old))),
        "changed_old_ids": [i for i, j in enumerate(new_from_old) if i != j],
        "new_from_old": new_from_old,
        "old_from_new": old_from_new,
        "kind": kind,
        "seed": seed,
        "description": (
            "synthetic controlled business-rule adaptation; "
            "not a naturally occurring privacy gain"
        ),
        "bijective": len(set(new_from_old)) == n_classes,
    }


def apply_label_map(label: int, mapping: list[int] | None) -> int:
    if mapping is None:
        return int(label)
    return int(mapping[int(label)])


def parse_prediction(
    text: str,
    view: LabelView,
    mode: str,
) -> tuple[int | None, bool]:
    """Strict parse of a model generation into a label id."""
    cleaned = " ".join(str(text).strip().split())
    if not cleaned:
        return None, True
    candidates = view.texts(mode)
    lookup = {item.casefold(): index for index, item in enumerate(candidates)}
    if cleaned.casefold() in lookup:
        return lookup[cleaned.casefold()], False
    for prefix in ("label:", "intent:", "answer:", "code:"):
        if cleaned.casefold().startswith(prefix):
            rest = cleaned[len(prefix):].strip().strip("\"'`")
            if rest.casefold() in lookup:
                return lookup[rest.casefold()], False
    # Unique containment fallback is intentionally omitted: invalid stays invalid.
    return None, True


def lookup_natural_to_mode(natural_id: int, view: LabelView, mode: str) -> int:
    """Public lookup from a natural-label prediction into the active label space."""
    if mode == "natural":
        return int(natural_id)
    if mode == "opaque":
        # Codes are a public renaming of the same class ids.
        return int(natural_id)
    raise ValueError(mode)
