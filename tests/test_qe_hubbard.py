"""Validation contracts for Quantum ESPRESSO Hubbard inputs."""

import pytest

from matsim_agents.backends.dft.qe_hubbard import validate_hubbard


def test_validate_hubbard_accepts_force_safe_projectors() -> None:
    for projector in ("atomic", "ortho-atomic"):
        validate_hubbard({"Fe": 3.0}, {"Fe": "3d"}, projector, ("Fe",))


def test_validate_hubbard_rejects_projectors_without_force_support() -> None:
    for projector in ("norm-atomic", "pseudo"):
        with pytest.raises(ValueError, match="hubbard_projector"):
            validate_hubbard({"Fe": 3.0}, {"Fe": "3d"}, projector, ("Fe",))
