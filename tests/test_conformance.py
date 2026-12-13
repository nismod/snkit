"""Run the conformance cases and check that the gallery can be generated.

The cases are defined in ``conformance/generate.py``; see ``conformance/README.md``.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "conformance"))

import generate  # noqa: E402
import run  # noqa: E402

CASES = generate.CASES


def make_examples():
    spec = importlib.util.spec_from_file_location("make_examples", ROOT / "docs" / "make_examples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_there_are_cases_of_both_tiers():
    assert any(name.startswith("operations/") for name in CASES)
    assert any(name.startswith("kernel/") for name in CASES)


@pytest.mark.parametrize("name", list(CASES))
def test_case(name):
    # build checks the inputs and results are valid networks; the comparison
    # then checks the case gives the same result once written as JSON
    case = json.loads(generate.dumps(generate.build(name, CASES[name])))
    problems = run.compare(run.run_case(case), case["expected"])
    assert not problems, "\n".join(problems)


def test_every_kernel_function_has_cases():
    covered = {case["function"] for name, case in CASES.items() if name.startswith("kernel/")}
    assert covered == set(run.KERNEL_OUTPUTS)


def test_generate_writes_the_cases_and_removes_stale_files(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    stale = tmp_path / "kernel" / "old" / "gone.json"
    stale.parent.mkdir(parents=True)
    stale.touch()
    (tmp_path / "operations").mkdir()

    generate.main()

    assert not stale.parent.exists()
    assert list(run.load_cases(root=tmp_path)) == sorted(CASES)


def test_compare_notices_differences():
    expected = {"nodes": [{"id": 0, "geometry": "POINT (0 0)", "name": None}], "edges": []}
    same = {"nodes": [{"id": 0, "geometry": "POINT (0.0 1e-12)"}], "edges": []}
    assert run.compare(same, expected) == []
    for other in (
        {"nodes": [{"id": 1, "geometry": "POINT (0 0)"}], "edges": []},
        {"nodes": [{"id": 0, "geometry": "POINT (0 0.001)"}], "edges": []},
        {"nodes": [{"id": 0, "geometry": "POINT (0 0)", "name": "a"}], "edges": []},
        {"nodes": [], "edges": []},
        {"error": True, "message": "refused"},
    ):
        assert run.compare(other, expected)
    assert run.compare({"error": True, "message": "refused"}, {"error": True}) == []
    assert run.compare(expected, {"error": True})


def test_example_gallery_from_cases(tmp_path, monkeypatch):
    examples = make_examples()
    cases = examples.ordered_cases()
    images = tmp_path / "_static" / "examples"
    images.mkdir(parents=True)
    (images / "stale.svg").touch()
    monkeypatch.setattr(examples, "draw", lambda case, path: path.write_text(case["title"], encoding="utf-8"))

    examples.main(tmp_path)

    page = (tmp_path / "examples.md").read_text(encoding="utf-8")
    expected = examples.image_names(cases)
    assert sorted(path.name for path in images.glob("*.svg")) == expected
    assert page.count("](_static/examples/") == len(expected)
    for filename in expected:
        assert f"](_static/examples/{filename})" in page
