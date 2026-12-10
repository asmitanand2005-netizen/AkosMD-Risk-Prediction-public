"""Independent, named random streams.

Every random draw in the generator comes from a stream named by its layer
and its purpose, for example ("population", "age") or ("body", "glycaemia").
All streams derive from the single seed in the config, so a run is fully
reproducible, and each stream is statistically independent of the others.

Why named streams instead of one generator per layer:
- Changing one part cannot re-roll another. Adding a new attribute, or a new
  kind of export mess, uses a new stream name and leaves every existing draw
  unchanged.
- One exception, by design: the care layer gives each member ONE stream
  ("care", "member_<idx>") and takes all of that member's draws from it in
  the order their care happens. Adding, removing or reordering a care draw
  therefore re-rolls every later care draw of the same member (never another
  member's, and never the body or the export). The golden checksums in
  tests/synth/test_golden.py catch such a change.
- Changing the number of members keeps existing members the same: member i
  gets the same age whether there are 1,000 or 1,001 members, because each
  attribute's stream is drawn in member order from its own start.

The stream for (layer, purpose) is SeedSequence(seed, spawn_key=(layer number,
CRC32 of the purpose name)). CRC32 is used because Python's built-in hash()
of a string changes between runs.
"""
from __future__ import annotations

import zlib

import numpy as np

LAYERS = ("population", "body", "care", "export")   # order fixed forever: new layers go at the end


def stream(seed: int, layer: str, purpose: str) -> np.random.Generator:
    if layer not in LAYERS:
        raise ValueError(f"unknown layer {layer!r}; expected one of {LAYERS}")
    key = (LAYERS.index(layer), zlib.crc32(purpose.encode("utf-8")))
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))
