from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

from .run_logging import _MetricFormatter


class DdpRunnerIsolationTest(unittest.TestCase):
    def test_metric_formatter_preserves_runner_log_style(self) -> None:
        formatter = _MetricFormatter(metric_sigfigs=4)

        self.assertEqual(
            formatter.format(
                {"loss": 0.012345, "accuracy": 0.98765, "overflow": 1000.1}
            ),
            "accuracy: 0.988 | loss: 0.012 | overflow: >1000",
        )
        self.assertEqual(
            _MetricFormatter(metric_sigfigs=None).format({"loss": 0.012345}),
            "loss: 0.012",
        )

    def test_public_api_imports_without_legacy_ddp_package(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "from common.training.ddp_runner import TrainingRunConfig",
            ],
            cwd=Path(__file__).resolve().parents[3],
            capture_output=True,
            check=False,
            text=True,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
