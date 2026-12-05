"""The Docker image installs from requirements*.lock; they must match uv.lock exactly."""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pins(path: Path) -> dict[str, str]:
    return dict(re.findall(r"^([a-z0-9_.-]+)==([^\s;]+)", path.read_text(), flags=re.M))


def test_exported_requirements_match_uv_lock():
    lock = {p["name"]: p["version"] for p in tomllib.loads((ROOT / "uv.lock").read_text())["package"]}
    exported = {**pins(ROOT / "requirements.lock"), **pins(ROOT / "requirements-dev.lock")}
    assert exported, "no pins found"
    for name, version in exported.items():
        assert lock.get(name) == version, f"{name}: requirements has {version}, uv.lock has {lock.get(name)}"
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    direct = [d.split("==")[0].lower() for d in project["project"]["dependencies"] + project["dependency-groups"]["dev"]]
    assert set(direct) <= set(exported), f"missing from exports: {set(direct) - set(exported)}"
