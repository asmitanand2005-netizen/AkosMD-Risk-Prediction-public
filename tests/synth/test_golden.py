"""Golden checksums of the whole generator, and a guard on random stream names.

The golden values pin every number the generator makes for 300 members, layer by layer (body,
care, export). If one changes, a change to the generator re-rolled or moved something: that must
be a deliberate, logged decision (DECISIONS.md) with the new values pasted in, never an accident.
A numpy or pandas upgrade can also change random numbers or formatting, so the checksums are only
compared when the installed versions of the packages the generator uses are exactly the locked
ones (requirements-lock.txt); otherwise the test is skipped and says why. Floats are compared at 10
significant digits, because numpy's exp and log can differ in the last bit between CPUs (found on
21 Oct 2026: two hidden truth columns differed between this container and GitHub's runners, while
every raw file was identical).
"""
import hashlib
import re
import zlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from akosmd_risk.synth import hashrand, rng
from akosmd_risk.synth.body import simulate_body
from akosmd_risk.synth.care import simulate_care
from akosmd_risk.synth.config import load_config
from akosmd_risk.synth.export import export_raw
from akosmd_risk.synth.population import make_population

LOCK = Path(__file__).resolve().parents[2] / "requirements-lock.txt"
PINNED = ("numpy", "pandas", "PyYAML", "tzdata")     # the packages whose versions can change the output
SIGNIFICANT = 10      # float digits compared (see _significant)

GOLDEN = {        # seed 42, 300 members
    "body": "e6cf0fb2096d2026db202eca40ceb00399cd046b83ce9faadaf97cf84e3ec71e",
    "care": "e97e8adb5bc9437de834182ae6ee096d87f640cc03afd33aecfd0df214749533",
    "export": "b6902d4b3445beb478f1213224d8e82403b3e0818add8d2b4b331ffd4fa2c056",
}


def _locked_versions() -> dict[str, str]:
    lines = [ln.strip() for ln in LOCK.read_text(encoding="utf-8").splitlines()]
    return dict(ln.split("==", 1) for ln in lines if ln and not ln.startswith("#"))


def _version_differences() -> list[str]:
    locked = _locked_versions()
    out = []
    for name in PINNED:
        try:
            have = version(name)
        except Exception:
            have = "not installed"
        if have != locked.get(name):
            out.append(f"{name} {have} (locked {locked.get(name)})")
    return out


def _significant(values: np.ndarray) -> np.ndarray:
    """Floats rounded to SIGNIFICANT digits. numpy picks its exp and log code by CPU (AVX-512 or not),
    so a value such as np.exp(x) can differ in its last bit between machines; a re-roll or a moved
    event changes far more than that."""
    return np.array([float(f"{v:.{SIGNIFICANT}g}") for v in values.ravel().tolist()]).reshape(values.shape)


def _digest_frame(h, name: str, df: pd.DataFrame) -> None:
    h.update(f"{name}:{list(df.columns)}:{[str(t) for t in df.dtypes]}:{len(df)}".encode())
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = _significant(df[c].to_numpy(dtype=float))
    h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())


def _digest_array(h, name: str, a) -> None:
    a = np.ascontiguousarray(np.asarray(a))
    h.update(f"{name}:{a.dtype}:{a.shape}".encode())
    h.update((_significant(a) if a.dtype.kind == "f" else a).tobytes())


def digests(n=300, seed=42) -> dict[str, str]:
    cfg = load_config()
    cfg["n_members"], cfg["seed"] = n, seed
    members = make_population(cfg)
    body = simulate_body(cfg, members)
    care = simulate_care(cfg, members, body)
    ex = export_raw(cfg, members, body, care)

    hb = hashlib.sha256()
    _digest_frame(hb, "members", body.members)
    _digest_array(hb, "months", body.months.asi8)
    for name in ("glyc_trend", "glyc_fluct", "sbp_trend", "sbp_fluct", "dbp_offset", "fpg_offset"):
        _digest_array(hb, name, getattr(body, name))

    hc = hashlib.sha256()
    for name in ("labs", "kiosk", "home_bp", "consults", "pharmacy", "truth", "lapses", "treated_bp", "treatment"):
        _digest_frame(hc, name, getattr(care, name))

    he = hashlib.sha256()
    for name in sorted(ex.files):
        _digest_frame(he, name, ex.files[name])
    _digest_frame(he, "key", ex.key)
    for name in sorted(ex.truth):
        _digest_frame(he, f"truth/{name}", ex.truth[name])
    return {"body": hb.hexdigest(), "care": hc.hexdigest(), "export": he.hexdigest()}


@pytest.fixture(scope="module")
def got():
    return digests()


def test_digests_are_reproducible(got):
    """The same seed twice gives the same digests (checked on any versions)."""
    assert digests() == got


@pytest.mark.parametrize("layer", list(GOLDEN))
def test_golden_checksum(got, layer):
    diff = _version_differences()
    if diff:
        pytest.skip("golden checksums hold for the locked versions only; installed: " + ", ".join(diff))
    assert got[layer] == GOLDEN[layer], f"{layer} changed: new digest {got[layer]}"


# ---------------------------------------------------------------- stream names

def _names_used(monkeypatch) -> tuple[set, set]:
    """Every (layer, purpose) given to rng.stream and every table/purpose given to RowRandom.bits
    while the generator runs on a small population."""
    streams, rows = set(), set()
    real_stream, real_bits = rng.stream, hashrand.RowRandom.bits

    def stream(seed, layer, purpose):
        streams.add((layer, purpose))
        return real_stream(seed, layer, purpose)

    def bits(self, purpose):
        rows.add(f"{self.table}/{purpose}")
        return real_bits(self, purpose)

    import akosmd_risk.synth.body as body_mod
    import akosmd_risk.synth.body_metrics as body_metrics_mod
    import akosmd_risk.synth.care as care_mod
    import akosmd_risk.synth.care_metrics as care_metrics_mod
    import akosmd_risk.synth.population as population_mod
    for mod in (rng, body_mod, body_metrics_mod, care_mod, care_metrics_mod, population_mod):
        monkeypatch.setattr(mod, "stream", stream)
    monkeypatch.setattr(hashrand.RowRandom, "bits", bits)

    from akosmd_risk.synth.body_metrics import body_metrics
    from akosmd_risk.synth.care_metrics import care_metrics
    cfg = load_config()
    cfg["n_members"], cfg["seed"] = 200, 3
    members = make_population(cfg)
    body = simulate_body(cfg, members)
    care = simulate_care(cfg, members, body)
    export_raw(cfg, members, body, care)
    body_metrics(cfg, members, body)
    care_metrics(cfg, members, body, care)
    return streams, rows


@pytest.mark.filterwarnings("ignore::RuntimeWarning")    # a 200-member run leaves some metric rates empty
def test_stream_names_never_share_a_crc32(monkeypatch):
    """A stream is keyed by (layer, CRC32 of its purpose), and a row hash by the CRC32 of
    "table/purpose", so two names with one CRC32 would silently share their random numbers. The
    member streams are checked up to 100,000 members, and the month-named body streams for every month
    from 1900 to 2100, not only those this run used."""
    streams, rows = _names_used(monkeypatch)
    assert any(p.startswith("member_") for _, p in streams) and len(rows) > 20
    fixed = {(layer, p) for layer, p in streams if not p.startswith("member_")}
    months = [str(m) for m in pd.period_range("1900-01", "2100-12", freq="M")]
    dated = {(layer, p[:-7]) for layer, p in fixed if re.fullmatch(r".*_\d{4}-\d{2}", p)}
    assert dated, "no month-named streams found"
    fixed |= {(layer, prefix + m) for layer, prefix in dated for m in months}
    n = max(load_config()["n_members"], 100_000)
    every = fixed | {("care", f"member_{i}") for i in range(n)}
    for layer in rng.LAYERS:
        names = [p for lay, p in every if lay == layer]
        crcs = {zlib.crc32(p.encode("utf-8")) for p in names}
        assert len(crcs) == len(names), f"two {layer} stream names share a CRC32"
    assert len({zlib.crc32(r.encode("utf-8")) for r in rows}) == len(rows), "two row-hash names share a CRC32"
