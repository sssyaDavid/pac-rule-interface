"""Reproducible fixed teacher-group manifests.

The manifest makes the protected identity explicit: a teacher is a persistent
group of demonstration record IDs reused for every query in a session.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


def canonical_fingerprint(rows: Sequence[Mapping[str, object]]) -> str:
    payload = json.dumps(
        list(rows), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class FixedTeacherGroups:
    seed: int
    group_size: int
    dataset_fingerprint: str
    groups: tuple[tuple[str, ...], ...]

    @property
    def teacher_count(self) -> int:
        return len(self.groups)

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "protected_unit": "persistent demonstration group",
            "seed": self.seed,
            "group_size": self.group_size,
            "teacher_count": self.teacher_count,
            "dataset_fingerprint": self.dataset_fingerprint,
            "groups": [list(group) for group in self.groups],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "FixedTeacherGroups":
        if value.get("version") != 1:
            raise ValueError("Unsupported fixed-group manifest version.")
        groups = tuple(tuple(str(item) for item in group) for group in value["groups"])
        result = cls(
            seed=int(value["seed"]),
            group_size=int(value["group_size"]),
            dataset_fingerprint=str(value["dataset_fingerprint"]),
            groups=groups,
        )
        result.validate()
        return result

    def validate(self, expected_fingerprint: str | None = None) -> None:
        if self.group_size < 1 or not self.groups:
            raise ValueError("The manifest must contain nonempty groups.")
        if any(len(group) != self.group_size for group in self.groups):
            raise ValueError("Every teacher group must have the declared group size.")
        flattened = [item for group in self.groups for item in group]
        if len(flattened) != len(set(flattened)):
            raise ValueError("Teacher groups must be pairwise disjoint.")
        if not self.dataset_fingerprint:
            raise ValueError("A dataset fingerprint is required.")
        if expected_fingerprint is not None and self.dataset_fingerprint != expected_fingerprint:
            raise ValueError("Dataset fingerprint does not match the manifest.")

    def save(self, path: Path) -> None:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    @classmethod
    def load(
        cls, path: Path, expected_fingerprint: str | None = None
    ) -> "FixedTeacherGroups":
        result = cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        result.validate(expected_fingerprint)
        return result


def build_fixed_groups(
    rows: Sequence[Mapping[str, object]],
    teacher_count: int,
    group_size: int,
    seed: int,
    id_key: str = "id",
) -> FixedTeacherGroups:
    if teacher_count < 1 or group_size < 1:
        raise ValueError("teacher_count and group_size must be positive.")
    ids = [str(row[id_key]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Dataset record IDs must be unique.")
    required = teacher_count * group_size
    if len(ids) < required:
        raise ValueError(f"Need {required} records, found {len(ids)}.")
    selected = np.random.default_rng(seed).choice(len(ids), required, replace=False)
    groups = tuple(
        tuple(ids[int(index)] for index in group)
        for group in selected.reshape(teacher_count, group_size)
    )
    result = FixedTeacherGroups(
        seed=seed,
        group_size=group_size,
        dataset_fingerprint=canonical_fingerprint(rows),
        groups=groups,
    )
    result.validate()
    return result


def complementary_membership_masks(
    teacher_count: int,
    world_count: int,
    seed: int,
    active_count: int | None = None,
) -> np.ndarray:
    if teacher_count < 2 or world_count < 2 or world_count % 2:
        raise ValueError("Need at least two teachers and a positive even world count.")
    active = teacher_count // 2 if active_count is None else active_count
    if active * 2 != teacher_count:
        raise ValueError("Complement pairing requires exactly half the teachers active.")
    rng = np.random.default_rng(seed)
    masks = np.zeros((world_count, teacher_count), dtype=np.uint8)
    seen: set[bytes] = set()
    for row in range(0, world_count, 2):
        while True:
            mask = np.zeros(teacher_count, dtype=np.uint8)
            mask[rng.choice(teacher_count, active, replace=False)] = 1
            inverse = 1 - mask
            if mask.tobytes() not in seen and inverse.tobytes() not in seen:
                break
        masks[row] = mask
        masks[row + 1] = inverse
        seen.update((mask.tobytes(), inverse.tobytes()))
    if not np.all(masks.sum(axis=0) * 2 == world_count):
        raise AssertionError("Complement construction must give every identity prior 0.5.")
    return masks


def validate_group_ids(
    groups: FixedTeacherGroups,
    available_ids: Iterable[str],
    expected_fingerprint: str | None = None,
) -> None:
    groups.validate(expected_fingerprint)
    available = {str(item) for item in available_ids}
    missing = sorted(
        item for group in groups.groups for item in group if item not in available
    )
    if missing:
        raise ValueError(f"Manifest references {len(missing)} missing records: {missing[:3]}")
