# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .orchestrator import Orchestrator

__all__ = ["Orchestrator"]


def __getattr__(name: str):
    if name == "Orchestrator":
        # Parser-only consumers should not initialize Kubernetes observers.
        from .orchestrator import Orchestrator

        globals()[name] = Orchestrator
        return Orchestrator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
