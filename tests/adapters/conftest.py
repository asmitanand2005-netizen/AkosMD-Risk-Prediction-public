"""Shared fixtures for the adapter tests: a small synthetic export written to disk,
with its answer key (which only the tests may read, never the adapter)."""
import pytest

from akosmd_risk.synth.body import simulate_body
from akosmd_risk.synth.care import simulate_care
from akosmd_risk.synth.config import load_config
from akosmd_risk.synth.export import export_raw, write_export
from akosmd_risk.synth.population import make_population


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    cfg = load_config()
    cfg["n_members"], cfg["seed"] = 1_500, 23
    members = make_population(cfg)
    body = simulate_body(cfg, members)
    care = simulate_care(cfg, members, body)
    export = export_raw(cfg, members, body, care)
    raw_dir = tmp_path_factory.mktemp("raw")
    write_export(export, raw_dir)
    return {"cfg": cfg, "members": members, "care": care, "export": export, "raw_dir": raw_dir}
