"""Historical checksum paths must resolve inside the new checkout, never the old one."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/replay_recorded.py"
SPEC = importlib.util.spec_from_file_location("replay_recorded", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_recorded_path_maps_even_if_original_checkout_exists(tmp_path):
    original = MODULE.RECORDED_ROOT / "src/semantic_drift/realignment.py"
    expected = tmp_path / "src/semantic_drift/realignment.py"
    assert MODULE.relocated_path(original, tmp_path) == expected


def test_relative_paths_and_other_absolute_roots_are_not_rewritten(tmp_path):
    for path in (Path("outputs/run/summary.json"), Path("/different/project/src/model.py")):
        assert MODULE.relocated_path(path, tmp_path) == path


def test_similar_directory_prefix_is_not_mistaken_for_recorded_root(tmp_path):
    path = Path(str(MODULE.RECORDED_ROOT) + "-other") / "src/model.py"
    assert MODULE.relocated_path(path, tmp_path) == path
