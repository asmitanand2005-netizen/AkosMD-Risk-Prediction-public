"""Shared fixtures: a small synthetic export run through the adapter. The label and feature tests read its
canonical tables, and the raw folder (whose hidden truth only the checking tests may read)."""
import pytest

from akosmd_risk.adapters.akosmd_v0.run import adapt
from akosmd_risk.synth.body import simulate_body
from akosmd_risk.synth.care import simulate_care
from akosmd_risk.synth.config import load_config
from akosmd_risk.synth.export import export_raw, write_export
from akosmd_risk.synth.population import make_population


@pytest.fixture(scope="session")
def adapted(tmp_path_factory):
    cfg = load_config()
    cfg["n_members"], cfg["seed"] = 3_000, 23
    members = make_population(cfg)
    body = simulate_body(cfg, members)
    care = simulate_care(cfg, members, body)
    raw_dir = tmp_path_factory.mktemp("raw")
    write_export(export_raw(cfg, members, body, care), raw_dir)
    return {"raw_dir": raw_dir, "tables": adapt(raw_dir).tables}
