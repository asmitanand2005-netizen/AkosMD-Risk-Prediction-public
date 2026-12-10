"""requirements.txt (allowed ranges) and requirements-lock.txt (exact versions)
must agree, so a fresh install reproduces the environment the tests ran in."""
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]


def _requirements(name: str) -> list[Requirement]:
    """Requirement lines of a file, skipping comments, blanks and pip options (-r, -e, --hash)."""
    reqs = []
    for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            reqs.append(Requirement(line))
    return reqs


def _applies_here(req: Requirement) -> bool:
    return req.marker is None or req.marker.evaluate()


def _locked() -> dict[str, Version]:
    pins = {}
    for req in _requirements("requirements-lock.txt"):
        [spec] = list(req.specifier)   # exactly one specifier per lock line
        assert spec.operator == "==", f"lock file line is not an exact pin: {req}"
        if _applies_here(req):
            pins[canonicalize_name(req.name)] = Version(spec.version)
    return pins


def test_every_requirement_is_pinned_within_its_range():
    pins = _locked()
    for req in filter(_applies_here, _requirements("requirements.txt")):
        name = canonicalize_name(req.name)
        assert name in pins, f"{req.name} is required but not in requirements-lock.txt"
        assert pins[name] in req.specifier, f"{req.name}=={pins[name]} is outside {req.specifier}"


@pytest.mark.locked_env
def test_installed_versions_match_the_lock():
    """Only meaningful where the environment was installed from the lock file
    (local .venv and the locked CI job); the compatibility CI job skips it."""
    for name, pinned in _locked().items():
        try:
            installed = Version(version(name))
        except PackageNotFoundError:
            pytest.fail(f"{name} is locked but not installed")
        assert installed == pinned, f"{name}: installed {installed}, locked {pinned}"
