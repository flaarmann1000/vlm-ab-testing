"""The A/B exports of the saftview viewer (A/B page, tab "external test"):

    data/ab_tests/ab_<time>/manifest.json                  groups of comparable items, render settings, votes format
    data/ab_tests/ab_<time>/images/<group>/<id>_<view>.png  xy / xz / yz alpha composites per item
    data/ab_tests/ab_<time>_key.json                       optional here: id -> checkpoint (un-blinds the debug UI only)
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

FORMAT = "saftview-ab/1"
DATA = Path(os.environ.get("VLM_AB_DATA") or Path(__file__).resolve().parents[1] / "data")   # $VLM_AB_DATA: another data folder
TESTS = DATA / "ab_tests"
RESULTS = DATA / "ab_results"


@dataclass
class Group:
    group: str
    data_version: str
    sample: str
    items: list[str]
    images: dict[str, dict[str, Path]] = field(repr=False)        # item id -> view -> png


RENDER_MODES = {"alpha composite": "alpha", "maximum intensity projection": "mip"}     # manifest render.mode -> panels


@dataclass
class Export:
    folder: Path
    groups: dict[str, Group]
    render: dict
    key: dict | None                                                # id -> {checkpoint, label, ...} when the key file is there

    @property
    def name(self) -> str:
        return self.folder.name

    def group_of(self, item: str) -> Group:
        return self.groups[self.item_group[item]]

    def __post_init__(self):
        self.item_group = {i: g.group for g in self.groups.values() for i in g.items}

    @property
    def panels(self) -> str:
        """alpha | mip, from the manifest's render mode (exports before the MIP option are alpha composites)"""
        m = self.render.get("mode")
        if m not in RENDER_MODES:
            raise ValueError(f"{self.folder}: unknown render mode {m!r} in manifest.json (one of {', '.join(RENDER_MODES)})")
        return RENDER_MODES[m]

    def label(self, item: str) -> str:
        """the model label when the key is there, else the id"""
        return self.key[item]["label"] if self.key and item in self.key else item


def find_exports(base: Path = TESTS) -> list[Path]:
    return sorted(p.parent for p in Path(base).glob("ab_*/manifest.json"))


def load(folder) -> Export:
    """Read and check an export: every image of the manifest must exist (raises with the missing ones)."""
    folder = Path(folder)
    mp = folder / "manifest.json"
    if not mp.exists():
        raise FileNotFoundError(f"{mp} not found -- copy the whole ab_<time> folder of the viewer's export")
    man = json.load(open(mp, encoding="utf-8"))
    if man.get("format") != FORMAT:
        raise ValueError(f"{mp}: format {man.get('format')!r}, expected {FORMAT!r}")
    groups, missing = {}, []
    for g in man["groups"]:
        imgs = {}
        for it in g["items"]:
            imgs[it["id"]] = {v: folder / rel for v, rel in it["images"].items()}
            missing += [str(p) for p in imgs[it["id"]].values() if not p.exists()]
        groups[g["group"]] = Group(g["group"], g["data_version"], g["sample"], [it["id"] for it in g["items"]], imgs)
    if missing:
        raise FileNotFoundError(f"{len(missing)} images of {mp} are missing, e.g. {missing[:3]}")
    kp = folder.parent / f"{folder.name}_key.json"
    key = json.load(open(kp, encoding="utf-8"))["items"] if kp.exists() else None
    return Export(folder, groups, man.get("render") or {}, key)
