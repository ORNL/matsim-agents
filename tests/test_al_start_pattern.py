"""AL labels keep the starting moment pattern for a moment-size head (PR #154 review)."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase.build import bulk

from matsim_agents.core.magnetic_labels import STARTING_MOMENTS_ARRAY
from matsim_agents.workflows.active_learning.labelling import _record_starting_pattern
from matsim_agents.workflows.active_learning.training import _trains_moment_head


def test_starting_signs_recorded_on_the_label():
    start = bulk("Cr", "bcc", a=2.88, cubic=True)
    start.set_initial_magnetic_moments([1.5, -1.5])
    label = start.copy()
    label.set_initial_magnetic_moments(None)
    _record_starting_pattern(SimpleNamespace(atoms=start, candidate_id="c"), label)
    assert np.array_equal(label.arrays[STARTING_MOMENTS_ARRAY], [1.0, -1.0])
    with pytest.raises(ValueError, match="starting moments"):
        _record_starting_pattern(SimpleNamespace(atoms=start, candidate_id="c"), label[:1])


def test_moment_head_detection(tmp_path):
    asks = SimpleNamespace(magnetic=SimpleNamespace(moment_head=True), backend="hydragnn")
    assert _trains_moment_head(asks)
    plain = SimpleNamespace(
        magnetic=None, backend="hydragnn", newhead_ft_config=None, logdir=tmp_path
    )
    assert not _trains_moment_head(plain)  # no newhead.json: nothing inherited
    assert not _trains_moment_head(SimpleNamespace(magnetic=None, backend="mace"))


def test_control_initializer_magnetic_metadata(tmp_path):
    import json

    from matsim_agents.backends.mlip.hydragnn_magnetic import magnetic_spec
    from matsim_agents.backends.mlip.hydragnn_newhead import initializer_magnetic

    assert initializer_magnetic(tmp_path) is None  # the GFM: no newhead.json
    (tmp_path / "newhead.json").write_text(json.dumps({"magnetic_features": None}))
    assert initializer_magnetic(tmp_path) is None  # a previous non-magnetic control
    spec = magnetic_spec(num_radial=4, cutoff=4.0, hidden_dim=16, moment_scale=2.0,
                         magnetizable_elements=["Cr"])  # fmt: skip
    (tmp_path / "newhead.json").write_text(json.dumps({"magnetic_features": spec}))
    assert initializer_magnetic(tmp_path) == spec  # a magnetic model: refused as a control
    (tmp_path / "newhead.json").write_text("{not json")
    with pytest.raises(ValueError, match="unreadable"):
        initializer_magnetic(tmp_path)
    (tmp_path / "newhead.json").write_text(json.dumps({"head": "x"}))
    with pytest.raises(ValueError, match="magnetic_features"):
        initializer_magnetic(tmp_path)
