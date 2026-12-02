# Copyright 2026 The Kubeflow Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Regression tests for collecting diagnostics from completed or failed runner Jobs."""

import json
import subprocess
from unittest.mock import patch

import pytest

from kubeflow.test.common import FAILED, SUCCESS, TestCase

from .run_in_cluster import run_example_in_cluster


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(name="complete", expected_status=SUCCESS, config={"condition": "Complete"}),
        TestCase(name="failed", expected_status=FAILED, config={"condition": "Failed"}),
        TestCase(
            name="failure target", expected_status=FAILED, config={"condition": "FailureTarget"}
        ),
        TestCase(name="timeout", expected_status=FAILED, config={"condition": None}),
        TestCase(name="API error", expected_status=FAILED, config={"error": "Forbidden"}),
        TestCase(name="API timeout", expected_status=FAILED, config={"query_timeout": True}),
    ],
)
def test_runner_collects_logs_before_cleanup(test_case: TestCase) -> None:
    """A failed Job must return its logs without waiting for the completion timeout."""
    commands: list[list[str]] = []
    status_queries = 0

    def kubectl(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        nonlocal status_queries
        commands.append(command)
        stdout, stderr, returncode = "", "", 0
        if command[1] == "wait":
            # The former completion-only wait loses diagnostics when CI cancels it.
            raise subprocess.TimeoutExpired(command, timeout=5)
        if command[1:3] == ["get", "job"]:
            if test_case.config.get("query_timeout"):
                raise subprocess.TimeoutExpired(command, timeout=5)
            status_queries += 1
            condition = test_case.config.get("condition") if status_queries > 1 else None
            stdout = json.dumps(
                {
                    "status": {
                        "conditions": (
                            [{"type": condition, "status": "True", "reason": "Finished"}]
                            if condition
                            else []
                        )
                    }
                }
            )
            if test_case.config.get("error"):
                returncode, stderr = 1, test_case.config["error"]
        elif command[1:3] == ["get", "pods"]:
            stdout = "runner-pod"
        elif command[1] == "logs":
            stdout = "Example output and underlying error"
        elif command[1] == "describe":
            stdout = "Runner diagnostics"
        return subprocess.CompletedProcess(command, returncode, stdout, stderr)

    with (
        patch("test.e2e.spark.run_in_cluster.subprocess.run", side_effect=kubectl),
        patch("test.e2e.spark.run_in_cluster.time.sleep"),
        patch("test.e2e.spark.run_in_cluster.time.monotonic", side_effect=range(20)),
    ):
        success, logs, description = run_example_in_cluster(
            "batch_job_lifecycle.py", "spark-test", "runner:local", timeout_sec=5
        )

    assert success == (test_case.expected_status == SUCCESS)
    assert logs == "Example output and underlying error"
    assert "Runner diagnostics" in description
    if "timeout" in test_case.name:
        assert "Timed out" in description
    elif test_case.config.get("error"):
        assert "Forbidden" in description
    elif not success:
        assert "Finished" in description
    logs_index = next(i for i, command in enumerate(commands) if command[1] == "logs")
    assert any(command[1:3] == ["delete", "job"] for command in commands[logs_index + 1 :])
