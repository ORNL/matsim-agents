"""Shared scientific method-signature contracts."""

import pytest

from matsim_agents.core.methods import method_signature, require_matching_method_signature


def test_method_signature_is_canonical_and_sensitive():
    a = method_signature({"backend": "qe", "functional": "PBE", "hubbard": {"Fe": 4.0}})
    b = method_signature({"hubbard": {"Fe": 4.0}, "functional": "PBE", "backend": "qe"})
    c = method_signature({"backend": "qe", "functional": "PBE", "hubbard": {"Fe": 5.0}})
    assert a == b
    assert a != c


def test_require_matching_method_signature_rejects_missing_or_mismatched():
    require_matching_method_signature("method-a", "method-a", scope="test")
    with pytest.raises(ValueError, match="requires an expected"):
        require_matching_method_signature(None, "method-a", scope="test")
    with pytest.raises(ValueError, match="requires an actual"):
        require_matching_method_signature("method-a", None, scope="test")
    with pytest.raises(ValueError, match="method mismatch"):
        require_matching_method_signature("method-a", "method-b", scope="test")
