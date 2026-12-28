# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""The response parser can be used without access to a Kubernetes cluster."""

import subprocess
import sys
import unittest


class TestOfflineParserImport(unittest.TestCase):
    def test_parser_import_does_not_load_kubeconfig(self):
        # A fresh interpreter is needed because a previous import can hide
        # import-time side effects in sys.modules. No cluster or API key is needed.
        script = """
from unittest.mock import patch
with patch("kubernetes.config.kube_config.load_kube_config",
           side_effect=AssertionError("parser should not load kubeconfig")):
    from aiopslab.orchestrator.parser import ResponseParser
    result = ResponseParser().parse('```\\nsubmit(["database"])\\n```')
    assert result["api_name"] == "submit"
    assert result["args"] == [["database"]]
"""
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_public_orchestrator_export(self):
        # Preserve the documented entry point, with actual cluster access mocked.
        script = """
from unittest.mock import patch
with patch("kubernetes.config.kube_config.load_kube_config"):
    from aiopslab.orchestrator import Orchestrator
    from aiopslab.orchestrator.orchestrator import Orchestrator as Implementation
    assert Orchestrator is Implementation
"""
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
