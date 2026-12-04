"""Command-line interface for matsim-agents (entry point: ``matsim-agents``)."""

import warnings

# Upstream LangGraph notice, printed on import; not actionable by CLI users.
warnings.filterwarnings("ignore", message=r"The default value of `allowed_objects` will change")

# Import order defines the order commands are listed in ``--help``.
from matsim_agents.cli import (  # noqa: E402, F401, I001  (register commands)
    runs,
    objective,
    exploration,
    interactive,
    active_learning,
    resources,
    ledger,
    neb,
    kinetics,
    properties,
    magnetic,
    benchmark,
    capabilities,
    external,
    coordination,
    inventory,
    defects,
    system,
    config_tools,
    tools,
    thermodynamics,
    numerical_convergence,
    alloy_ce,
)
from matsim_agents.cli._app import app  # noqa: E402

__all__ = ["app"]
