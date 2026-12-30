import json
from pathlib import Path

from ase.calculators.mixing import SumCalculator

from matsim_agents.workflows.radiation.cascade_workers import cascade_task


def test_worker_calculators_get_distinct_directories(tmp_path, monkeypatch):
    from matsim_agents.workflows.radiation import integrated
    from matsim_agents.workflows.radiation.cascade_workers import _CASCADE_CACHE

    class Calc:
        implemented_properties = ["energy"]

        def __init__(self):
            self.directory = "."

    mlip = Calc()
    zbl = Calc()
    sum_calc = SumCalculator([mlip, zbl])

    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "3")
    monkeypatch.setattr(integrated, "build_calculator", lambda _cfg: (sum_calc, object()))
    monkeypatch.setattr(integrated, "DisplacementSpectrum", type("S", (), {}))
    cfg = type("Config", (), {"potential": type("Potential", (), {"short_range": "zbl"})()})()
    monkeypatch.setattr(
        integrated,
        "IntegratedCascadeConfig",
        type("C", (), {"model_validate": classmethod(lambda cls, value: cfg)}),
    )
    import matsim_agents.workflows.radiation.cascade_study as study

    monkeypatch.setattr(study, "run_task", lambda task, calcs, out, **kw: {"id": task["id"]})
    _CASCADE_CACHE.clear()
    payload = {
        "config": {"potential": {"short_range": "zbl"}},
        "task": {"id": 7},
        "tasks_dir": str(tmp_path),
        "spectrum_file": None,
        "calculator_key": "test",
    }
    result = cascade_task(json.dumps(payload))
    expected = tmp_path / ".worker-calculators" / "3"
    assert mlip.directory == str(expected / "0")
    assert zbl.directory == str(expected / "1")
    assert Path(mlip.directory).parent == expected
    assert result == {"id": 7}
