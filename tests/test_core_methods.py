##############################################################################
# Copyright (c) 2026, Oak Ridge National Laboratory                          #
# All rights reserved.                                                       #
#                                                                            #
# This file is part of MATSIM-AGENTS and is distributed under a BSD 3-clause #
# license. For the licensing terms see the LICENSE file in the top-level     #
# directory.                                                                 #
#                                                                            #
# SPDX-License-Identifier: BSD-3-Clause                                      #
##############################################################################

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
