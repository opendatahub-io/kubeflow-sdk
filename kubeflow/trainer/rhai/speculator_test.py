# Copyright 2025 The Kubeflow Authors.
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

"""Tests for SpeculativeDecodingTrainer and CRD conversion."""

import json

from kubeflow_trainer_api import models
import pytest

from kubeflow.test.common import FAILED, SUCCESS, TestCase
from kubeflow.trainer.constants import constants
from kubeflow.trainer.rhai.instrumentation.speculator_progression import (
    _create_speculator_progression_instrumentation,
)
from kubeflow.trainer.rhai.speculator import (
    _REGEN_SUPPORTED_DATASETS,
    SpeculativeDecodingTrainer as _SpeculativeDecodingTrainer,
    SpeculatorConfig,
    SpeculatorMode,
    SpeculatorsKwargs,
    SpeculatorType,
    VLLMSpeculativeConfig,
    _render_speculator_training_script,
    _setup_eagle3_model,
    _update_draft_config_for_inference,
    apply_speculator_sidecar_overrides,
    get_trainer_cr_from_speculator_trainer,
)
from kubeflow.trainer.types import types


class SpeculativeDecodingTrainer(_SpeculativeDecodingTrainer):
    """Default preset-based fixtures to the supported regeneration flow."""

    def __init__(self, *args, **kwargs):
        if kwargs.get("dataset_name") in _REGEN_SUPPORTED_DATASETS:
            kwargs.setdefault("regenerate_responses", True)
        super().__init__(*args, **kwargs)


def test_vllm_config_defaults():
    """Test unset named options are omitted from the vLLM JSON object."""
    vllm = VLLMSpeculativeConfig()
    config = SpeculatorConfig()

    assert vllm.enforce_eager is None
    assert vllm.max_model_len is None
    assert vllm.max_num_seqs is None
    assert vllm.to_dict() == {}
    assert config.vllm_speculative_config is None
    assert config.preprocessing_kwargs.to_dict() == {}
    assert config.training_kwargs.to_dict() == {}


def test_speculators_kwargs_preserves_upstream_values():
    options = SpeculatorsKwargs(skip_token_freq=False, minimum_valid_tokens=12)

    assert options.to_dict() == {
        "skip_token_freq": False,
        "minimum_valid_tokens": 12,
    }


def test_speculator_config_requires_speculators_kwargs_objects():
    with pytest.raises(ValueError, match="preprocessing_kwargs must be a SpeculatorsKwargs"):
        SpeculatorConfig(preprocessing_kwargs={"skip_token_freq": False})


@pytest.mark.parametrize("train_data_ratio", [0, -0.1, 1, True, "0.99"])
def test_training_kwargs_reject_invalid_train_data_ratio(train_data_ratio):
    with pytest.raises(
        ValueError,
        match=r"training_kwargs\['train_data_ratio'\] must be a number between 0 and 1",
    ):
        SpeculatorConfig(training_kwargs=SpeculatorsKwargs(train_data_ratio=train_data_ratio))


@pytest.mark.parametrize("request_timeout", [0, -1, True, "300"])
def test_preprocessing_request_timeout_must_be_positive_number(request_timeout):
    with pytest.raises(
        ValueError,
        match=r"preprocessing_kwargs\['request_timeout'\] must be a positive finite number",
    ):
        SpeculatorConfig(preprocessing_kwargs=SpeculatorsKwargs(request_timeout=request_timeout))


def test_new_config_fields_are_keyword_only():
    """New options don't shift the existing positional dataclass arguments."""
    from inspect import Parameter, signature

    config_parameters = signature(SpeculatorConfig).parameters
    assert config_parameters["preprocessing_kwargs"].kind is Parameter.KEYWORD_ONLY
    assert config_parameters["training_kwargs"].kind is Parameter.KEYWORD_ONLY
    assert config_parameters["target_layer_ids"].kind is Parameter.POSITIONAL_OR_KEYWORD

    trainer_parameters = signature(_SpeculativeDecodingTrainer).parameters
    assert trainer_parameters["vllm_max_model_len"].kind is Parameter.KEYWORD_ONLY
    assert trainer_parameters["config"].kind is Parameter.POSITIONAL_OR_KEYWORD


def test_data_only_rejects_training_kwargs():
    with pytest.raises(ValueError, match=r"config\.training_kwargs is only supported"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.DATA_ONLY,
            dataset_name="ultrachat",
            output_dir="pvc://test-pvc/output",
            vllm_resources={"nvidia.com/gpu": 1},
            config=SpeculatorConfig(
                training_kwargs=SpeculatorsKwargs(optimizer="muon"),
            ),
        )


def test_train_only_rejects_preprocessing_kwargs():
    with pytest.raises(ValueError, match=r"config\.preprocessing_kwargs is only supported"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/data",
            output_dir="pvc://test-pvc/output",
            config=SpeculatorConfig(
                preprocessing_kwargs=SpeculatorsKwargs(skip_token_freq=False),
            ),
        )


@pytest.mark.parametrize(
    "field_value",
    [{"max_model_len": 2048}, "invalid"],
)
def test_speculator_config_validates_nested_vllm_config_type(field_value):
    """Reject values that are not VLLMSpeculativeConfig instances."""
    with pytest.raises(
        ValueError,
        match=(
            r"vllm_speculative_config must be a VLLMSpeculativeConfig object or None, "
            r"but got (dict|str)\. Wrap the options, for example: "
            r"VLLMSpeculativeConfig\(max_model_len=2048\)\."
        ),
    ):
        SpeculatorConfig(vllm_speculative_config=field_value)


def test_vllm_config_accepts_kwargs_and_preserves_json_types():
    """Accept version-dependent attributes without validation or type coercion."""
    config = VLLMSpeculativeConfig(
        enforce_eager=True,
        max_model_len=2048,
        max_num_seqs=0,
        parallel_drafting=False,
        future_zero_option=0,
        future_speculative_option_v999={"enabled": True},
        acceptance_schedule=[1, 0, False],
        nested_config={"enabled": True, "threshold": None},
        custom_null=None,
    )

    expected = {
        "enforce_eager": True,
        "max_model_len": 2048,
        "max_num_seqs": 0,
        "parallel_drafting": False,
        "future_zero_option": 0,
        "future_speculative_option_v999": {"enabled": True},
        "acceptance_schedule": [1, 0, False],
        "nested_config": {"enabled": True, "threshold": None},
        "custom_null": None,
    }
    assert config.to_dict() == expected
    assert json.loads(json.dumps(config.to_dict())) == expected


def test_vllm_config_is_keyword_only():
    """Require named speculative options to be passed by keyword."""
    with pytest.raises(TypeError):
        VLLMSpeculativeConfig(True)


def test_empty_vllm_config_sends_extraction_defaults():
    """Send the complete extraction config when an empty config object is supplied."""
    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/speculator-output",
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(
            target_layer_ids=[0, 7, 14, 27],
            vllm_speculative_config=VLLMSpeculativeConfig(),
        ),
    )

    patch = apply_speculator_sidecar_overrides(trainer, [])[0]
    pod_spec = patch["trainingRuntimeSpec"]["template"]["spec"]["replicatedJobs"][0]["template"][
        "spec"
    ]["template"]["spec"]
    env = {entry["name"]: entry["value"] for entry in pod_spec["initContainers"][0]["env"]}

    assert "SPECULATOR_MAX_MODEL_LEN" not in env
    assert json.loads(env["SPECULATOR_VLLM_SPECULATIVE_CONFIG"]) == {
        "method": "extract_hidden_states",
        "num_speculative_tokens": 1,
        "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": [0, 7, 14, 27]}},
    }


@pytest.mark.parametrize(
    "speculator_type", [SpeculatorType.DFLASH, SpeculatorType.DFLASH2, SpeculatorType.DSPARK]
)
def test_vllm_speculative_config_uses_dflash_key(speculator_type):
    """DFlash-family sidecar configs use 'aux_hidden_state_layer_ids', not the Eagle3 key."""
    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        speculator_type=speculator_type,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/speculator-output",
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(
            target_layer_ids=[0, 7, 14, 27],
            vllm_speculative_config=VLLMSpeculativeConfig(),
        ),
    )

    patch = apply_speculator_sidecar_overrides(trainer, [])[0]
    pod_spec = patch["trainingRuntimeSpec"]["template"]["spec"]["replicatedJobs"][0]["template"][
        "spec"
    ]["template"]["spec"]
    env = {entry["name"]: entry["value"] for entry in pod_spec["initContainers"][0]["env"]}

    speculative_config = json.loads(env["SPECULATOR_VLLM_SPECULATIVE_CONFIG"])
    assert speculative_config["draft_model_config"]["hf_config"] == {
        "aux_hidden_state_layer_ids": [0, 7, 14, 27]
    }


def test_non_json_speculative_value_raises_native_serialization_error():
    """Let json.dumps report values that cannot be serialized to the RuntimePatch env."""
    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/speculator-output",
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(
            target_layer_ids=[2, 16, 29, 31],
            vllm_speculative_config=VLLMSpeculativeConfig(custom_value=object()),
        ),
    )

    with pytest.raises(TypeError, match="not JSON serializable"):
        apply_speculator_sidecar_overrides(trainer, [])


@pytest.mark.parametrize("gpu_count", [0, -1, 1.5, True, "invalid"])
def test_trainer_rejects_invalid_vllm_gpu_count(gpu_count):
    with pytest.raises(ValueError, match=r"vllm_resources\['nvidia.com/gpu'\]"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.DATA_ONLY,
            dataset_name="ultrachat",
            output_dir="pvc://test-pvc/output",
            vllm_resources={"nvidia.com/gpu": gpu_count},
        )


def test_speculator_trainer_keeps_vllm_settings_at_root():
    """Test legacy vLLM settings stay at the trainer root."""
    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1, "memory": "96Gi"},
        vllm_gpu_memory_utilization=0.85,
        vllm_max_model_len=12288,
        vllm_readiness_timeout_minutes=120,
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    assert trainer.vllm_resources == {"nvidia.com/gpu": 1, "memory": "96Gi"}
    assert trainer.vllm_gpu_memory_utilization == 0.85
    assert trainer.vllm_max_model_len == 12288
    assert trainer.vllm_readiness_timeout_minutes == 120

    script = _render_speculator_training_script(trainer)
    assert "vllm_readiness_timeout_minutes=120" in script


@pytest.mark.parametrize("gpu_memory_utilization", [0, -0.1, 1.1, "0.9", True])
def test_trainer_rejects_invalid_vllm_gpu_memory_utilization(gpu_memory_utilization):
    """Test root-level vLLM memory utilization validation."""
    with pytest.raises(ValueError, match="vllm_gpu_memory_utilization"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/data",
            output_dir="pvc://test-pvc/output",
            vllm_gpu_memory_utilization=gpu_memory_utilization,
        )


@pytest.mark.parametrize("max_model_len", [0, -1, 1.5, "12288", True])
def test_trainer_rejects_invalid_vllm_max_model_len(max_model_len):
    """Test root-level vLLM maximum model length validation."""
    with pytest.raises(ValueError, match="vllm_max_model_len"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/data",
            output_dir="pvc://test-pvc/output",
            vllm_max_model_len=max_model_len,
        )


@pytest.mark.parametrize("readiness_timeout_minutes", [0, -1, 1.5, "60", True])
def test_trainer_rejects_invalid_vllm_readiness_timeout(readiness_timeout_minutes):
    """Test root-level vLLM readiness timeout validation."""
    with pytest.raises(ValueError, match="vllm_readiness_timeout_minutes"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/data",
            output_dir="pvc://test-pvc/output",
            vllm_readiness_timeout_minutes=readiness_timeout_minutes,
        )


def test_speculator_trainer_initialization():
    """Test SpeculativeDecodingTrainer initialization with default values."""
    print("Executing test: SpeculativeDecodingTrainer initialization with defaults")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    assert trainer.verifier_model == "Qwen/Qwen3-8B"
    assert trainer.speculator_type == SpeculatorType.EAGLE3
    assert trainer.mode == SpeculatorMode.TRAIN_ONLY
    assert trainer.hidden_states_path == "pvc://test-pvc/hidden_states"
    assert trainer.epochs == 3
    assert trainer.lr == 1e-4
    assert trainer.total_seq_len == 2048
    assert trainer.training_resources == {"nvidia.com/gpu": 1}
    assert trainer.vllm_resources is None
    assert trainer.vllm_gpu_memory_utilization == 0.9
    assert trainer.vllm_max_model_len is None
    assert trainer.vllm_endpoint is None
    assert trainer.vllm_readiness_timeout_minutes == 60
    assert trainer.config.target_layer_ids == [2, 16, 29, 31]
    assert trainer.packages_to_install is None
    assert trainer.pip_index_urls == list(constants.DEFAULT_PIP_INDEX_URLS)
    assert trainer.env is None
    assert trainer.output_dir == "pvc://test-pvc/output"
    assert trainer.enable_progression_tracking is True
    assert trainer.metrics_port == 28080
    assert trainer.metrics_poll_interval_seconds == 30

    print("test execution complete")


def test_target_layer_ids_rejects_fewer_than_two_layers():
    """Test that a target_layer_ids list shorter than 2 is rejected."""
    print("Executing test: target_layer_ids rejects fewer than 2 layers")

    with pytest.raises(ValueError, match="must have at least 2 layers"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/arrow_dataset",
            output_dir="pvc://test-pvc/output",
            config=SpeculatorConfig(target_layer_ids=[18]),
        )

    print("test execution complete")


@pytest.mark.parametrize("speculator_type", [SpeculatorType.DFLASH2, SpeculatorType.DSPARK])
def test_target_layer_ids_accepts_custom_layer_count(speculator_type):
    """Test that a non-default layer count (e.g. a 5-layer DFlash2/DSpark recipe) is accepted.

    Upstream speculators 0.9.0 resolves target_layer_ids generically for every
    speculator type (see speculators.models.utils.resolve_target_layer_ids); the
    SDK's own convention of appending one trailing "target distribution" layer on
    top of the real auxiliary layers isn't limited to the 3-auxiliary-layer default.
    """
    print(f"Executing test: target_layer_ids accepts custom layer count for {speculator_type}")

    # 5 real auxiliary layers (2, 10, 18, 26, 34) + 1 trailing layer (36) that
    # launch_vllm.py's --include-last-layer would append for a 36-layer verifier.
    custom_layer_ids = [2, 10, 18, 26, 34, 36]
    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        speculator_type=speculator_type,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=custom_layer_ids),
    )

    assert trainer.config.target_layer_ids == custom_layer_ids

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")
    assert f"target_layer_ids={custom_layer_ids!r}" in script

    print("test execution complete")


def test_speculator_trainer_with_custom_config():
    """Test SpeculativeDecodingTrainer with custom configuration."""
    print("Executing test: SpeculativeDecodingTrainer with custom configuration")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="meta-llama/Llama-3.1-70B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 2},
        speculator_type=SpeculatorType.EAGLE3,
        hidden_states_path="pvc://shared/hidden_states",
        data_path="pvc://shared/arrow_dataset",
        output_dir="pvc://shared/checkpoints/eagle3",
        epochs=5,
        lr=5e-5,
        total_seq_len=4096,
        packages_to_install=["speculators==0.9.0"],
        pip_index_urls=["https://custom.pypi.org/simple"],
        env={"WANDB_DISABLED": "true"},
        enable_progression_tracking=True,
        metrics_port=28090,
        metrics_poll_interval_seconds=60,
        config=SpeculatorConfig(
            num_layers=1,
            ttt_steps=5,
            hidden_states_dtype="float16",
            target_layer_ids=[2, 16, 29, 31],
        ),
    )

    assert trainer.verifier_model == "meta-llama/Llama-3.1-70B"
    assert trainer.speculator_type == SpeculatorType.EAGLE3
    assert trainer.hidden_states_path == "pvc://shared/hidden_states"
    assert trainer.output_dir == "pvc://shared/checkpoints/eagle3"
    assert trainer.epochs == 5
    assert trainer.lr == 5e-5
    assert trainer.total_seq_len == 4096
    assert trainer.training_resources == {"nvidia.com/gpu": 2}
    assert trainer.packages_to_install == ["speculators==0.9.0"]
    assert trainer.pip_index_urls == ["https://custom.pypi.org/simple"]
    assert trainer.env == {"WANDB_DISABLED": "true"}
    assert trainer.metrics_port == 28090
    assert trainer.metrics_poll_interval_seconds == 60
    assert trainer.config.ttt_steps == 5
    assert trainer.config.hidden_states_dtype == "float16"

    print("test execution complete")


def test_speculator_mode_train_only_requires_hidden_states():
    """Test that TRAIN_ONLY mode requires hidden_states_path."""
    print("Executing test: TRAIN_ONLY mode requires hidden_states_path")

    with pytest.raises(ValueError, match="hidden_states_path is required for TRAIN_ONLY"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )

    print("test execution complete")


def test_speculator_mode_train_only_requires_data_path():
    """Test that TRAIN_ONLY mode requires data_path."""
    print("Executing test: TRAIN_ONLY mode requires data_path")

    with pytest.raises(ValueError, match="data_path is required for TRAIN_ONLY mode"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            output_dir="pvc://test-pvc/output",
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="port too low (1023)",
            expected_status=FAILED,
            config={"metrics_port": 1023},
            expected_error=ValueError,
        ),
        TestCase(
            name="port too high (65536)",
            expected_status=FAILED,
            config={"metrics_port": 65536},
            expected_error=ValueError,
        ),
        TestCase(
            name="port minimum boundary (1024)",
            expected_status=SUCCESS,
            config={"metrics_port": 1024},
            expected_output=1024,
        ),
        TestCase(
            name="port maximum boundary (65535)",
            expected_status=SUCCESS,
            config={"metrics_port": 65535},
            expected_output=65535,
        ),
    ],
)
def test_metrics_port_validation(test_case):
    """Test metrics_port validation."""
    print(f"Executing test: {test_case.name}")

    try:
        trainer = SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/arrow_dataset",
            output_dir="pvc://test-pvc/output",
            metrics_port=test_case.config["metrics_port"],
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )

        assert test_case.expected_status == SUCCESS
        assert trainer.metrics_port == test_case.expected_output

    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="poll interval too low (4 seconds)",
            expected_status=FAILED,
            config={"metrics_poll_interval_seconds": 4},
            expected_error=ValueError,
        ),
        TestCase(
            name="poll interval too high (301 seconds)",
            expected_status=FAILED,
            config={"metrics_poll_interval_seconds": 301},
            expected_error=ValueError,
        ),
        TestCase(
            name="poll interval minimum boundary (5 seconds)",
            expected_status=SUCCESS,
            config={"metrics_poll_interval_seconds": 5},
            expected_output=5,
        ),
        TestCase(
            name="poll interval maximum boundary (300 seconds)",
            expected_status=SUCCESS,
            config={"metrics_poll_interval_seconds": 300},
            expected_output=300,
        ),
    ],
)
def test_metrics_poll_interval_validation(test_case):
    """Test metrics_poll_interval_seconds validation."""
    print(f"Executing test: {test_case.name}")

    try:
        trainer = SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/arrow_dataset",
            output_dir="pvc://test-pvc/output",
            metrics_poll_interval_seconds=test_case.config["metrics_poll_interval_seconds"],
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )

        assert test_case.expected_status == SUCCESS
        assert trainer.metrics_poll_interval_seconds == test_case.expected_output

    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error

    print("test execution complete")


def test_non_pvc_output_dir_not_supported():
    """Test that non-PVC output_dir raises ValueError."""
    print("Executing test: non-PVC output_dir not supported")

    with pytest.raises(ValueError, match="output_dir must use a PVC URI"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/arrow_dataset",
            output_dir="s3://my-bucket/checkpoints",
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )

    with pytest.raises(ValueError, match="output_dir must use a PVC URI"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/arrow_dataset",
            output_dir="gcs://my-bucket/checkpoints",
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )

    print("test execution complete")


def test_pvc_output_dir_normalized():
    """Test that PVC output_dir is normalized."""
    print("Executing test: PVC output_dir normalization")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://my-pvc/hidden_states",
        data_path="pvc://my-pvc/arrow_dataset",
        output_dir="pvc://my-pvc/checkpoints/",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    assert trainer.output_dir == "pvc://my-pvc/checkpoints"

    print("test execution complete")


def test_training_script_content():
    """Test that generated training script contains expected CLI arguments."""
    print("Executing test: Training script content")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        epochs=5,
        lr=1e-5,
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "_speculator_train_only" in script
    assert "verifier_model='Qwen/Qwen3-8B'" in script
    assert "hidden_states_path='/mnt/kubeflow-checkpoints/hidden_states'" in script
    assert "save_path='/mnt/kubeflow-checkpoints/output'" in script
    assert "epochs=5" in script
    assert "lr=1e-05" in script
    assert "total_seq_len=2048" in script
    assert "hidden_states_dtype='bfloat16'" in script

    print("test execution complete")


def test_training_script_trainer_config_fields():
    """Test that generated script passes all TrainerConfig fields from SpeculatorConfig."""
    print("Executing test: Training script TrainerConfig fields")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(
            target_layer_ids=[2, 16, 29, 31],
            scheduler_type="cosine",
            scheduler_warmup_steps=100,
            scheduler_total_steps=5000,
            scheduler_num_cosine_cycles=1.0,
            checkpoint_freq=0.5,
            save_best=True,
            log_freq=10,
            resume_from_checkpoint=True,
        ),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "scheduler_type='cosine'" in script
    assert "scheduler_warmup_steps=100" in script
    assert "scheduler_total_steps=5000" in script
    assert "scheduler_num_cosine_cycles=1.0" in script
    assert "checkpoint_freq=0.5" in script
    assert "save_best=True" in script
    assert "log_freq=10" in script
    assert "resume_from_checkpoint=True" in script

    print("test execution complete")


def test_training_script_trainer_config_defaults():
    """Test that default SpeculatorConfig passes correct defaults for TrainerConfig fields."""
    print("Executing test: Training script TrainerConfig defaults")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "scheduler_type='linear'" in script
    assert "scheduler_warmup_steps=None" in script
    assert "scheduler_total_steps=None" in script
    assert "scheduler_num_cosine_cycles=0.5" in script
    assert "checkpoint_freq=1.0" in script
    assert "save_best=False" in script
    assert "log_freq=1" in script
    assert "resume_from_checkpoint=False" in script

    print("test execution complete")


def test_training_script_with_pvc_output_dir():
    """Test that output_dir PVC URI resolves to correct save_path in training script."""
    print("Executing test: Training script with PVC output_dir")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://shared/hidden_states",
        data_path="pvc://shared/arrow_dataset",
        output_dir="pvc://shared/speculator_output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "/mnt/kubeflow-checkpoints/speculator_output" in script

    print("test execution complete")


def test_train_only_requires_output_dir():
    """Test that TRAIN_ONLY mode requires output_dir."""
    print("Executing test: TRAIN_ONLY mode requires output_dir")

    with pytest.raises(ValueError, match="output_dir is required for TRAIN_ONLY mode"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/arrow_dataset",
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )

    print("test execution complete")


def test_training_script_custom_total_seq_len():
    """Test that generated script uses custom total_seq_len value."""
    print("Executing test: Training script custom total_seq_len")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        total_seq_len=2048,
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "total_seq_len=2048" in script
    assert "total_seq_len=8192" not in script

    print("test execution complete")


def test_training_script_custom_hidden_states_dtype():
    """Test that generated script uses custom hidden_states_dtype value."""
    print("Executing test: Training script custom hidden_states_dtype")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(hidden_states_dtype="float16", target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "hidden_states_dtype='float16'" in script
    assert "hidden_states_dtype='bfloat16'" not in script

    print("test execution complete")


def test_hidden_states_dtype_validation():
    """Test that invalid hidden_states_dtype raises ValueError."""
    print("Executing test: hidden_states_dtype validation")

    with pytest.raises(ValueError, match="config.hidden_states_dtype must be one of"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/arrow_dataset",
            output_dir="pvc://test-pvc/output",
            config=SpeculatorConfig(
                hidden_states_dtype="float64", target_layer_ids=[2, 16, 29, 31]
            ),
        )

    print("test execution complete")


def test_training_script_distributed_batch_sampler():
    """Test that in-process training function is used for distributed training."""
    print("Executing test: Training script distributed batch sampler")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "_speculator_train_only" in script
    assert "MultipackDistributedBatchSamplerV2" in script
    assert "maybe_setup_distributed()" in script

    print("test execution complete")


def test_train_only_script_includes_config_fix():
    """Test that TRAIN_ONLY script includes the draft config updater."""
    print("Executing test: TRAIN_ONLY script includes config fix function")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    # Verify function definition is injected
    assert "_update_draft_config_for_inference" in script
    assert "def _update_draft_config_for_inference(" in script

    # Verify function is called after training with fallback logic
    assert "inference-compatible" in script
    assert "target_hidden_size=verifier_config.hidden_size" in script

    # Verify it's called after trainer.run_training()
    assert "trainer.run_training()" in script
    script_after_training = script.split("trainer.run_training()")[1]
    assert "_update_draft_config_for_inference(" in script_after_training

    print("test execution complete")


def test_update_draft_config_for_inference(tmp_path):
    """Test that only unpatched Eagle3 draft configs are updated atomically."""
    draft_path = tmp_path / "0"
    draft_path.mkdir()
    draft_config_path = draft_path / "config.json"
    draft_config_path.write_text(json.dumps({"eagle_aux_hidden_state_layer_ids": [2, 16, 29, 31]}))
    verifier_config_path = tmp_path / "verifier" / "config.json"
    verifier_config_path.parent.mkdir()
    verifier_config_path.write_text(json.dumps({"hidden_size": 4096}))
    patched_config_path = tmp_path / "checkpoint_best" / "config.json"
    patched_config_path.parent.mkdir()
    patched_config_path.write_text(
        json.dumps({"eagle_aux_hidden_state_layer_ids": [2, 16, 29], "other": True})
    )

    _update_draft_config_for_inference(
        str(tmp_path),
        target_hidden_size=1024,
        speculator_type="eagle3",
        target_layer_ids=[2, 16, 29, 31],
    )

    draft_config = json.loads(draft_config_path.read_text())
    assert draft_config["eagle_aux_hidden_state_layer_ids"] == [2, 16, 29]
    assert draft_config["target_hidden_size"] == 1024
    assert json.loads(verifier_config_path.read_text()) == {"hidden_size": 4096}
    assert json.loads(patched_config_path.read_text()) == {
        "eagle_aux_hidden_state_layer_ids": [2, 16, 29],
        "other": True,
    }


def test_online_script_includes_config_fix():
    """Test that ONLINE script includes the draft config updater."""
    print("Executing test: ONLINE script includes config fix function")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="pvc://shared/model",
        mode=SpeculatorMode.ONLINE,
        dataset_name="magpie",
        output_dir="pvc://shared/output",
        training_resources={"nvidia.com/gpu": 1, "memory": "16Gi"},
        vllm_resources={"nvidia.com/gpu": 1, "memory": "32Gi"},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    # Verify function definition is injected
    assert "_update_draft_config_for_inference" in script
    assert "def _update_draft_config_for_inference(" in script

    # Verify function is called after training with fallback logic
    assert "inference-compatible" in script
    assert "target_hidden_size=verifier_config.hidden_size" in script

    # Verify it's called after trainer.run_training()
    assert "trainer.run_training()" in script
    script_after_training = script.split("trainer.run_training()")[1]
    assert "_update_draft_config_for_inference(" in script_after_training

    print("test execution complete")


def test_data_only_script_excludes_config_fix():
    """Test that DATA_ONLY script does NOT include config fix (no training)."""
    print("Executing test: DATA_ONLY script excludes config fix function")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="meta-llama/Llama-3.1-8B-Instruct",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://shared/datagen_output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    # DATA_ONLY mode does data extraction only, no training, so no config fix
    assert "_update_draft_config_for_inference" not in script

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="epochs must be positive integer",
            expected_status=FAILED,
            config={"epochs": 0},
            expected_error=ValueError,
        ),
        TestCase(
            name="lr must be positive number",
            expected_status=FAILED,
            config={"lr": -1e-4},
            expected_error=ValueError,
        ),
        TestCase(
            name="total_seq_len must be positive integer",
            expected_status=FAILED,
            config={"total_seq_len": 0},
            expected_error=ValueError,
        ),
    ],
)
def test_numeric_field_validation(test_case):
    """Test that numeric fields are validated for type and range."""
    print(f"Executing test: {test_case.name}")

    try:
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/arrow_dataset",
            output_dir="pvc://test-pvc/output",
            **test_case.config,
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )

        assert test_case.expected_status == SUCCESS

    except Exception as e:
        assert test_case.expected_status == FAILED
        assert type(e) is test_case.expected_error

    print("test execution complete")


def test_crd_conversion_train_only():
    """Test CRD conversion for TRAIN_ONLY mode."""
    print("Executing test: CRD conversion for TRAIN_ONLY")

    runtime = types.Runtime(
        name="test-runtime",
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="pytorch",
            image="registry.redhat.io/rhaii/model-opt-cuda-rhel9:3.5",
        ),
    )

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    trainer_crd = get_trainer_cr_from_speculator_trainer(runtime, trainer)

    assert trainer_crd.command is not None

    script = " ".join(trainer_crd.command) if trainer_crd.command else ""
    assert "speculator_train.py" in script
    assert "Qwen/Qwen3-8B" in script

    print("test execution complete")


def test_crd_conversion_with_env_vars():
    """Test that user env vars appear in CRD."""
    print("Executing test: CRD conversion with env vars")

    runtime = types.Runtime(
        name="test-runtime",
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="pytorch",
            image="registry.redhat.io/rhaii/model-opt-cuda-rhel9:3.5",
        ),
    )

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        env={"WANDB_DISABLED": "true", "NCCL_DEBUG": "INFO"},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    trainer_crd = get_trainer_cr_from_speculator_trainer(runtime, trainer)

    assert trainer_crd.env is not None
    env_names = {e.name for e in trainer_crd.env}
    assert "WANDB_DISABLED" in env_names
    assert "NCCL_DEBUG" in env_names

    wandb_env = next(e for e in trainer_crd.env if e.name == "WANDB_DISABLED")
    assert wandb_env.value == "true"

    print("test execution complete")


def test_crd_conversion_no_env_vars():
    """Test CRD conversion when no env vars are provided."""
    print("Executing test: CRD conversion without env vars")

    runtime = types.Runtime(
        name="test-runtime",
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="pytorch",
            image="registry.redhat.io/rhaii/model-opt-cuda-rhel9:3.5",
        ),
    )

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    trainer_crd = get_trainer_cr_from_speculator_trainer(runtime, trainer)

    assert trainer_crd.env is None

    print("test execution complete")


def test_crd_conversion_with_training_resources():
    """Test CRD conversion with training_resources."""
    print("Executing test: CRD conversion with training_resources")

    runtime = types.Runtime(
        name="test-runtime",
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="pytorch",
            image="registry.redhat.io/rhaii/model-opt-cuda-rhel9:3.5",
        ),
    )

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 2},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    trainer_crd = get_trainer_cr_from_speculator_trainer(runtime, trainer)

    assert trainer_crd.resources_per_node is not None

    print("test execution complete")


def test_crd_uses_torchrun_entrypoint_for_train_only():
    """Test that CRD conversion sets torchrun as the entrypoint for TRAIN_ONLY."""
    print("Executing test: CRD uses torchrun entrypoint for TRAIN_ONLY")

    runtime = types.Runtime(
        name="test-runtime",
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="pytorch",
            image="registry.redhat.io/rhaii/model-opt-cuda-rhel9:3.5",
        ),
    )

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    get_trainer_cr_from_speculator_trainer(runtime, trainer)

    assert runtime.trainer.command == constants.TORCH_COMMAND

    print("test execution complete")


def test_crd_uses_python_entrypoint_for_data_only():
    """Test that CRD conversion sets plain python as the entrypoint for DATA_ONLY."""
    print("Executing test: CRD uses python entrypoint for DATA_ONLY")

    runtime = types.Runtime(
        name="test-runtime",
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="pytorch",
            image="registry.redhat.io/rhaii/cuda-ubi9:3.5",
        ),
    )

    trainer = SpeculativeDecodingTrainer(
        verifier_model="meta-llama/Llama-3.1-8B-Instruct",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    get_trainer_cr_from_speculator_trainer(runtime, trainer)

    assert runtime.trainer.command == constants.DEFAULT_COMMAND

    print("test execution complete")


@pytest.mark.parametrize(
    "test_case",
    [
        TestCase(
            name="trainer with progression tracking disabled",
            expected_status=SUCCESS,
            config={"enable_progression_tracking": False},
        ),
        TestCase(
            name="trainer with progression tracking enabled (defaults)",
            expected_status=SUCCESS,
            config={"enable_progression_tracking": True},
        ),
        TestCase(
            name="trainer with custom port",
            expected_status=SUCCESS,
            config={
                "enable_progression_tracking": True,
                "metrics_port": 8888,
            },
        ),
        TestCase(
            name="trainer with long poll interval",
            expected_status=SUCCESS,
            config={
                "enable_progression_tracking": True,
                "metrics_poll_interval_seconds": 120,
            },
        ),
    ],
)
def test_speculator_trainer_configurations(test_case):
    """Test various SpeculativeDecodingTrainer configurations."""
    print(f"Executing test: {test_case.name}")

    try:
        trainer = SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/arrow_dataset",
            output_dir="pvc://test-pvc/output",
            **test_case.config,
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )

        assert test_case.expected_status == SUCCESS

        for key, value in test_case.config.items():
            assert getattr(trainer, key) == value

    except Exception as e:
        if test_case.expected_error:
            assert type(e) is test_case.expected_error
        else:
            raise

    print("test execution complete")


def test_speculator_enum_values():
    """Test enum values for SpeculatorMode and SpeculatorType."""
    print("Executing test: Enum values")

    assert SpeculatorMode.TRAIN_ONLY.value == "train_only"
    assert SpeculatorMode.DATA_ONLY.value == "data_only"
    assert SpeculatorMode.OFFLINE.value == "offline"
    assert SpeculatorMode.ONLINE.value == "online"
    assert SpeculatorType.EAGLE3.value == "eagle3"
    assert SpeculatorType.DFLASH.value == "dflash"
    assert SpeculatorType.DFLASH2.value == "dflash2"
    assert SpeculatorType.DSPARK.value == "dspark"

    print("test execution complete")


def test_progression_tracking_injected_when_enabled():
    """Test that progression tracking code is injected when enabled."""
    print("Executing test: Progression tracking injected when enabled")

    runtime = types.Runtime(
        name="test-runtime",
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="pytorch",
            image="registry.redhat.io/rhaii/model-opt-cuda-rhel9:3.5",
        ),
    )

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        enable_progression_tracking=True,
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    trainer_crd = get_trainer_cr_from_speculator_trainer(runtime, trainer)

    script = " ".join(trainer_crd.command) if trainer_crd.command else ""
    assert "Speculator Progression Tracking" in script
    assert "apply_progression_tracking" in script
    assert "MetricsHandler" in script
    assert "SpeculatorMetricsHTTPHandler" in script

    print("test execution complete")


def test_progression_tracking_not_injected_when_disabled():
    """Test that progression tracking code is NOT injected when disabled."""
    print("Executing test: Progression tracking not injected when disabled")

    runtime = types.Runtime(
        name="test-runtime",
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="pytorch",
            image="registry.redhat.io/rhaii/model-opt-cuda-rhel9:3.5",
        ),
    )

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        enable_progression_tracking=False,
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    trainer_crd = get_trainer_cr_from_speculator_trainer(runtime, trainer)

    script = " ".join(trainer_crd.command) if trainer_crd.command else ""
    assert "Speculator Progression Tracking" not in script
    assert "apply_progression_tracking" not in script

    print("test execution complete")


def test_progression_instrumentation_returns_callable():
    """Test that _create_speculator_progression_instrumentation returns valid tuple."""
    print("Executing test: Progression instrumentation returns callable")

    apply_fn, start_data_fn, handler_class, _, _ = _create_speculator_progression_instrumentation(
        metrics_port=28080,
        mode="train_only",
        num_epochs=3,
    )

    assert callable(apply_fn)
    assert callable(start_data_fn)
    assert handler_class is not None

    print("test execution complete")


def test_progression_instrumentation_schema_transform():
    """Test that the HTTP handler transforms speculators metrics to controller schema."""
    print("Executing test: Progression instrumentation schema transform")

    _, _, handler_class, _, _ = _create_speculator_progression_instrumentation(
        metrics_port=28080,
        mode="train_only",
        num_epochs=3,
    )

    handler = handler_class.__new__(handler_class)
    result = handler._training_progress(scale=100, offset=0)

    assert result["trainMetrics"] is None

    print("test execution complete")


def test_hidden_states_path_normalization():
    """Test that hidden_states_path is normalized."""
    print("Executing test: hidden_states_path normalization")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://shared//hidden_states/",
        data_path="pvc://shared/arrow_dataset",
        output_dir="pvc://shared/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    assert trainer.hidden_states_path == "pvc://shared/hidden_states"

    print("test execution complete")


def test_hidden_states_path_unsupported_scheme():
    """Test that non-PVC URI schemes for hidden_states_path raise NotImplementedError."""
    print("Executing test: hidden_states_path unsupported scheme")

    with pytest.raises(ValueError, match="hidden_states_path must use a PVC URI"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="s3://bucket/hidden_states",
            data_path="pvc://shared/arrow_dataset",
            output_dir="pvc://shared/output",
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )

    print("test execution complete")


def test_hidden_states_path_bare_path_rejected():
    """Test that bare paths for hidden_states_path are rejected."""
    print("Executing test: hidden_states_path bare path rejected")

    with pytest.raises(ValueError, match="hidden_states_path must use a PVC URI"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="/mnt/data/hidden_states",
            data_path="pvc://test-pvc/arrow_dataset",
            output_dir="pvc://test-pvc/output",
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )

    print("test execution complete")


def test_data_only_requires_dataset_name():
    """Test that DATA_ONLY mode requires dataset_name."""
    print("Executing test: DATA_ONLY mode requires dataset_name")

    with pytest.raises(ValueError, match="dataset_name is required for DATA_ONLY mode"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.DATA_ONLY,
            vllm_resources={"nvidia.com/gpu": 1},
            training_resources={"nvidia.com/gpu": 1},
            output_dir="pvc://test-pvc/output",
        )

    print("test execution complete")


def test_regeneration_supported_builtin_dataset_list():
    """Track the upstream response-regeneration presets supported by the SDK."""
    assert _REGEN_SUPPORTED_DATASETS == (
        "sharegpt",
        "ultrachat",
        "gsm8k",
        "magpie",
        "nemotron",
        "open-perfectblend",
        "hermes-fc",
    )


@pytest.mark.parametrize("dataset_name", _REGEN_SUPPORTED_DATASETS)
def test_builtin_dataset_requires_regeneration_when_disabled(dataset_name):
    with pytest.raises(ValueError, match="requires regenerate_responses=True"):
        _SpeculativeDecodingTrainer(
            verifier_model="pvc://test-pvc/model",
            mode=SpeculatorMode.DATA_ONLY,
            dataset_name=dataset_name,
            regenerate_responses=False,
            output_dir="pvc://test-pvc/output",
            vllm_resources={"nvidia.com/gpu": 1},
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )


@pytest.mark.parametrize("dataset_name", _REGEN_SUPPORTED_DATASETS)
def test_builtin_dataset_is_valid_with_regeneration(dataset_name):
    trainer = _SpeculativeDecodingTrainer(
        verifier_model="pvc://test-pvc/model",
        mode=SpeculatorMode.DATA_ONLY,
        dataset_name=dataset_name,
        regenerate_responses=True,
        output_dir="pvc://test-pvc/output",
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    assert trainer.dataset_name == dataset_name
    assert trainer.regenerate_responses is True


def test_pvc_dataset_is_valid_without_regeneration():
    trainer = _SpeculativeDecodingTrainer(
        verifier_model="pvc://test-pvc/model",
        mode=SpeculatorMode.DATA_ONLY,
        dataset_name="pvc://test-pvc/data.jsonl",
        regenerate_responses=False,
        output_dir="pvc://test-pvc/output",
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    assert trainer.dataset_name == "pvc://test-pvc/data.jsonl"
    assert trainer.regenerate_responses is False


def test_pvc_dataset_is_not_a_regeneration_preset():
    with pytest.raises(ValueError, match="requires dataset_name to be a built-in preset"):
        _SpeculativeDecodingTrainer(
            verifier_model="pvc://test-pvc/model",
            mode=SpeculatorMode.DATA_ONLY,
            dataset_name="pvc://test-pvc/data.jsonl",
            regenerate_responses=True,
            output_dir="pvc://test-pvc/output",
            vllm_resources={"nvidia.com/gpu": 1},
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )


def test_data_only_requires_output_dir():
    """Test that DATA_ONLY mode requires output_dir."""
    print("Executing test: DATA_ONLY mode requires output_dir")

    with pytest.raises(ValueError, match="output_dir is required for DATA_ONLY mode"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.DATA_ONLY,
            vllm_resources={"nvidia.com/gpu": 1},
            training_resources={"nvidia.com/gpu": 1},
            dataset_name="ultrachat",
        )

    print("test execution complete")


def test_data_only_valid():
    """Test that DATA_ONLY mode with required fields succeeds."""
    print("Executing test: DATA_ONLY mode valid configuration")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    assert trainer.mode == SpeculatorMode.DATA_ONLY
    assert trainer.dataset_name == "ultrachat"
    assert trainer.output_dir == "pvc://test-pvc/output"
    assert trainer.hidden_states_path is None

    print("test execution complete")


def test_data_only_renders_correct_script():
    """Test that DATA_ONLY generates script with _speculator_data_only call."""
    print("Executing test: DATA_ONLY renders correct script")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="meta-llama/Llama-3.1-8B-Instruct",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://shared/datagen_output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "_speculator_data_only(" in script
    assert "_speculator_train_only(" not in script
    assert "verifier_model='meta-llama/Llama-3.1-8B-Instruct'" in script
    assert "dataset_name='ultrachat'" in script
    assert "/mnt/kubeflow-checkpoints/datagen_output" in script
    assert "EXTRACTION_INCOMPLETE_MARKER" in script

    print("test execution complete")


def test_data_only_script_passes_world_size_and_rank():
    """Test that datagen command passes --world-size and --rank from env vars."""
    print("Executing test: DATA_ONLY script passes world-size and rank")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert '"--world-size"' in script
    assert '"--rank"' in script

    print("test execution complete")


def test_data_only_script_uses_local_offline_generation_script():
    """Test DATA_ONLY embeds and runs the bundled Speculators 0.9.0 script."""
    import ast
    import base64
    from pathlib import Path

    trainer = SpeculativeDecodingTrainer(
        verifier_model="meta-llama/Llama-3.1-8B-Instruct",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://shared/datagen_output",
        config=SpeculatorConfig(
            target_layer_ids=[2, 16, 29, 31],
            preprocessing_kwargs=SpeculatorsKwargs(request_timeout=300),
        ),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "_DATAGEN_SCRIPT_B64" in script
    assert "base64.b64decode(_DATAGEN_SCRIPT_B64)" in script
    assert 'script_path = "/tmp/generate_offline_data.py"' in script
    assert "sys.executable,\n        script_path" in script
    assert "preprocessing_kwargs={'request_timeout': 300}" in script
    assert 'preprocessing_options.pop("request_timeout", 120.0)' in script
    assert '"--request-timeout"' in script
    assert '"--preprocessed-data"' in script
    assert '"--output"' in script
    assert "preprocessing_kwargs=preprocessing_options" in script
    assert "/tmp/data_generation_offline.py" not in script

    encoded_script = next(
        line.partition("=")[2].strip()
        for line in script.splitlines()
        if line.startswith("_DATAGEN_SCRIPT_B64 = ")
    )
    embedded_script = base64.b64decode(ast.literal_eval(encoded_script))
    local_script = Path(__file__).parent / "scripts" / "generate_offline_data.py"
    assert embedded_script == local_script.read_bytes()
    embedded_source = embedded_script.decode("utf-8")
    assert 'if __name__ == "__main__":' in embedded_source
    assert "typer.run(generate_offline_data)" in embedded_source
    assert "if trainer_hidden_states_dir:" in embedded_source
    assert "filename = os.path.basename(hidden_states_path)" in embedded_source
    assert (
        "hidden_states_path = os.path.join(trainer_hidden_states_dir, filename)" in embedded_source
    )
    assert "hidden_states_dir = Path(output)" in embedded_source


def test_data_only_regeneration_uses_speculators_cli():
    """Test that response regeneration invokes the packaged Speculators command."""
    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        dataset_name="ultrachat",
        regenerate_responses=True,
        output_dir="pvc://test-pvc/output",
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )
    script = _render_speculator_training_script(trainer)

    assert '"-m"' in script
    assert '"speculators"' in script
    assert '"regenerate-responses"' in script
    assert '"--endpoint"' in script
    assert '"--dataset"' in script
    assert '"--outfile"' in script
    assert '"--limit"' in script
    assert "_REGEN_SCRIPT_B64" not in script
    assert "/tmp/response_regeneration.py" not in script
    assert "Built-in response-regeneration datasets:" in script


def test_data_progression_returns_callable():
    """Test that unified instrumentation in data_only mode returns valid tuple."""
    print("Executing test: Data progression instrumentation returns callable")

    apply_fn, start_fn, handler_class, _, _ = _create_speculator_progression_instrumentation(
        metrics_port=28080,
        mode="data_only",
    )

    assert callable(apply_fn)
    assert callable(start_fn)
    assert handler_class is not None

    print("test execution complete")


def test_data_progression_handler_counts_files(tmp_path):
    """Test that handler counts hs_*.safetensors files in data_only mode."""
    print("Executing test: Data progression handler counts files")

    _, start_fn, handler_class, _, _ = _create_speculator_progression_instrumentation(
        metrics_port=28080,
        mode="data_only",
    )

    hs_dir = tmp_path / "hidden_states"
    hs_dir.mkdir()
    (hs_dir / "hs_0.safetensors").write_text("")
    (hs_dir / "hs_1.safetensors").write_text("")
    (hs_dir / "hs_2.safetensors").write_text("")
    (hs_dir / "other_file.txt").write_text("")

    start_fn(str(hs_dir), 10)

    handler = handler_class.__new__(handler_class)
    result = handler._data_progress(scale=100, offset=0)

    assert result["currentStep"] == 3
    assert result["totalSteps"] == 10
    assert result["progressPercentage"] == 30
    assert result["currentEpoch"] is None
    assert result["totalEpochs"] is None
    assert result["trainMetrics"] is None

    print("test execution complete")


def test_data_progression_handler_empty_dir(tmp_path):
    """Test that handler returns 0% when no hidden states files exist."""
    print("Executing test: Data progression handler empty directory")

    _, start_fn, handler_class, _, _ = _create_speculator_progression_instrumentation(
        metrics_port=28080,
        mode="data_only",
    )

    hs_dir = tmp_path / "hidden_states"
    hs_dir.mkdir()

    start_fn(str(hs_dir), 50)

    handler = handler_class.__new__(handler_class)
    result = handler._data_progress(scale=100, offset=0)

    assert result["currentStep"] == 0
    assert result["totalSteps"] == 50
    assert result["progressPercentage"] == 0
    assert result["estimatedRemainingSeconds"] is None

    print("test execution complete")


def test_data_progression_handler_complete(tmp_path):
    """Test that handler returns 100% when all files are generated."""
    print("Executing test: Data progression handler complete")

    _, start_fn, handler_class, _, _ = _create_speculator_progression_instrumentation(
        metrics_port=28080,
        mode="data_only",
    )

    hs_dir = tmp_path / "hidden_states"
    hs_dir.mkdir()
    for i in range(5):
        (hs_dir / f"hs_{i}.safetensors").write_text("")

    start_fn(str(hs_dir), 5)

    handler = handler_class.__new__(handler_class)
    result = handler._data_progress(scale=100, offset=0)

    assert result["currentStep"] == 5
    assert result["totalSteps"] == 5
    assert result["progressPercentage"] == 100

    print("test execution complete")


def test_data_progression_handler_not_started():
    """Test that handler returns nulls when data tracking not yet started."""
    print("Executing test: Data progression handler not started")

    _, _, handler_class, _, _ = _create_speculator_progression_instrumentation(
        metrics_port=28080,
        mode="data_only",
    )

    handler = handler_class.__new__(handler_class)
    result = handler._data_progress(scale=100, offset=0)

    assert result["progressPercentage"] is None
    assert result["currentStep"] is None
    assert result["totalSteps"] is None

    print("test execution complete")


def test_data_only_script_contains_progress_server_call():
    """Test that DATA_ONLY rendered script contains _start_data_progress_server call."""
    print("Executing test: DATA_ONLY script contains progress server call")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    assert "_start_data_progress_server" in script

    print("test execution complete")


def test_data_only_progression_tracking_injected():
    """Test that DATA_ONLY mode injects unified progression instrumentation."""
    print("Executing test: DATA_ONLY progression tracking injected")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        enable_progression_tracking=True,
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    runtime = types.Runtime(
        name="test-runtime",
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="pytorch",
            image="test-image:latest",
        ),
    )

    trainer_crd = get_trainer_cr_from_speculator_trainer(runtime, trainer)
    bash_script = trainer_crd.command[2]

    assert "Speculator Progression Tracking" in bash_script
    assert "_create_speculator_progression_instrumentation" in bash_script
    assert "mode='data_only'" in bash_script

    print("test execution complete")


def test_data_only_script_contains_marker_logic():
    """Test that DATA_ONLY script contains per-rank incomplete marker check and cleanup."""
    print("Executing test: DATA_ONLY script contains marker logic")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "EXTRACTION_INCOMPLETE_MARKER" in script
    assert "Previous data extraction" in script
    assert "os.remove(incomplete_marker)" in script

    print("test execution complete")


def test_train_only_script_contains_training_function():
    """Test that TRAIN_ONLY script includes training function."""
    print("Executing test: TRAIN_ONLY script contains training function")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "EXTRACTION_INCOMPLETE_MARKER" in script
    assert "_speculator_train_only" in script

    print("test execution complete")


def test_data_only_script_contains_vllm_health_check():
    """Test that DATA_ONLY script contains vLLM health check for external endpoint."""
    print("Executing test: DATA_ONLY script contains vLLM health check")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "/health" in script
    assert "vLLM server is ready" in script
    assert "did not become ready within" in script

    print("test execution complete")


def test_data_only_script_skips_completed_extraction():
    """Test that DATA_ONLY script skips extraction when hidden states already exist."""
    print("Executing test: DATA_ONLY script skips completed extraction")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert ".safetensors" in script
    assert "Data extraction already completed. Skipping." in script

    print("test execution complete")


def test_apply_speculator_sidecar_overrides():
    """Test sidecar overrides add correct init container config."""
    print("Executing test: apply_speculator_sidecar_overrides")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="pvc://shared/models/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://shared/speculator/run1",
        vllm_resources={"nvidia.com/gpu": 2},
        vllm_gpu_memory_utilization=0.85,
        vllm_max_model_len=12288,
        config=SpeculatorConfig(target_layer_ids=[2, 18, 33, 35]),
    )

    result = apply_speculator_sidecar_overrides(trainer, [])

    assert len(result) == 1
    sdk_patch = result[0]
    assert sdk_patch["manager"] == "trainer.kubeflow.org/kubeflow-sdk"

    pod_spec = sdk_patch["trainingRuntimeSpec"]["template"]["spec"]["replicatedJobs"][0][
        "template"
    ]["spec"]["template"]["spec"]
    init_containers = pod_spec["initContainers"]
    assert len(init_containers) == 1

    sidecar = init_containers[0]
    assert sidecar["name"] == "vllm-sidecar"

    env_dict = {e["name"]: e["value"] for e in sidecar["env"]}
    assert env_dict["SPECULATOR_VERIFIER_MODEL"] == "/mnt/kubeflow-checkpoints/models/Qwen3-8B"
    assert env_dict["SPECULATOR_HS_PATH"] == (
        "/mnt/kubeflow-checkpoints/speculator/run1/hidden_states"
    )
    assert env_dict["SPECULATOR_GPU_MEM_UTIL"] == "0.85"
    assert env_dict["SPECULATOR_VLLM_GPU_COUNT"] == "2"
    assert env_dict["SPECULATOR_MAX_MODEL_LEN"] == "12288"
    assert env_dict["SPECULATOR_TARGET_LAYER_IDS"] == "2,18,33,35"
    assert "command" not in sidecar
    assert "args" not in sidecar
    assert "SPECULATOR_VLLM_SPECULATIVE_CONFIG" not in env_dict

    assert sidecar["volumeMounts"][0]["name"] == "checkpoint-storage"
    assert sidecar["volumeMounts"][0]["mountPath"] == "/mnt/kubeflow-checkpoints"
    assert sidecar["volumeMounts"][1] == {
        "name": "vllm-shm",
        "mountPath": "/dev/shm",
    }
    assert pod_spec["volumes"] == [
        {"name": "vllm-shm", "emptyDir": {"medium": "Memory", "sizeLimit": "2Gi"}}
    ]

    assert sidecar["resources"]["limits"]["nvidia.com/gpu"] == "2"
    assert sidecar["resources"]["requests"]["nvidia.com/gpu"] == "2"

    print("test execution complete")


@pytest.mark.parametrize(
    "mode", [SpeculatorMode.DATA_ONLY, SpeculatorMode.ONLINE], ids=lambda mode: mode.value
)
@pytest.mark.parametrize(
    ("dataset_name", "expected_tool_env"),
    [
        (
            "hermes-fc",
            {
                "SPECULATOR_VLLM_ENABLE_AUTO_TOOL_CHOICE": "true",
                "SPECULATOR_VLLM_TOOL_CALL_PARSER": "hermes",
            },
        ),
        ("ultrachat", {}),
    ],
)
def test_sidecar_tool_call_settings_are_only_enabled_for_hermes_fc(
    mode: SpeculatorMode,
    dataset_name: str,
    expected_tool_env: dict[str, str],
) -> None:
    trainer = _SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=mode,
        training_resources={"nvidia.com/gpu": 1},
        dataset_name=dataset_name,
        regenerate_responses=True,
        output_dir="pvc://test-pvc/output",
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    patch = apply_speculator_sidecar_overrides(trainer, [])[0]
    pod_spec = patch["trainingRuntimeSpec"]["template"]["spec"]["replicatedJobs"][0]["template"][
        "spec"
    ]["template"]["spec"]
    sidecar_env = {
        entry["name"]: entry["value"]
        for entry in pod_spec["initContainers"][0]["env"]
        if entry["name"]
        in {
            "SPECULATOR_VLLM_ENABLE_AUTO_TOOL_CHOICE",
            "SPECULATOR_VLLM_TOOL_CALL_PARSER",
        }
    }

    assert sidecar_env == expected_tool_env


@pytest.mark.parametrize(
    "mode", [SpeculatorMode.DATA_ONLY, SpeculatorMode.ONLINE], ids=lambda mode: mode.value
)
def test_speculative_config_merges_into_runtime_patch(mode: SpeculatorMode) -> None:
    """Send complete speculative JSON through and preserve native RuntimePatch values."""
    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=mode,
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(
            target_layer_ids=[2, 16, 29, 31],
            vllm_speculative_config=VLLMSpeculativeConfig(
                enforce_eager=True,
                max_model_len=2048,
                max_num_seqs=3,
                num_speculative_tokens=2,
                parallel_drafting=False,
                draft_model_config={"hf_config": {"custom_setting": [0, False, None]}},
                optional_attribute=None,
            ),
        ),
    )

    expected_speculative_config = {
        "method": "extract_hidden_states",
        "num_speculative_tokens": 1,
        "draft_model_config": {
            "hf_config": {
                "eagle_aux_hidden_state_layer_ids": [2, 16, 29, 31],
                "custom_setting": [0, False, None],
            }
        },
        "enforce_eager": True,
        "max_model_len": 2048,
        "max_num_seqs": 3,
        "parallel_drafting": False,
        "optional_attribute": None,
    }

    raw_patch = apply_speculator_sidecar_overrides(trainer, [])[0]
    typed_patch = models.TrainerV1alpha1RuntimePatch.from_dict(raw_patch).to_dict()

    for patch in (raw_patch, typed_patch):
        pod_spec = patch["trainingRuntimeSpec"]["template"]["spec"]["replicatedJobs"][0][
            "template"
        ]["spec"]["template"]["spec"]
        sidecar = pod_spec["initContainers"][0]
        assert sidecar["name"] == "vllm-sidecar"
        assert "command" not in sidecar
        assert "args" not in sidecar
        assert {"name": "vllm-shm", "mountPath": "/dev/shm"} in sidecar["volumeMounts"]
        assert {
            "name": "vllm-shm",
            "emptyDir": {"medium": "Memory", "sizeLimit": "2Gi"},
        } in pod_spec["volumes"]
        env_dict = {env["name"]: env["value"] for env in sidecar["env"]}
        assert "SPECULATOR_VLLM_EXTRA_ARGS" not in env_dict
        assert json.loads(env_dict["SPECULATOR_VLLM_SPECULATIVE_CONFIG"]) == (
            expected_speculative_config
        )


def test_apply_speculator_sidecar_overrides_preserves_existing():
    """Test sidecar overrides preserve existing pod template overrides."""
    print("Executing test: sidecar overrides preserve existing overrides")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://shared/output",
        config=SpeculatorConfig(target_layer_ids=[2, 18, 33, 35]),
    )

    existing = [
        {
            "manager": "trainer.kubeflow.org/kubeflow-sdk",
            "trainingRuntimeSpec": {
                "template": {
                    "spec": {
                        "replicatedJobs": [
                            {
                                "name": "node",
                                "template": {
                                    "spec": {
                                        "template": {
                                            "spec": {
                                                "volumes": [
                                                    {
                                                        "name": "checkpoint-storage",
                                                        "persistentVolumeClaim": {
                                                            "claimName": "shared"
                                                        },
                                                    }
                                                ],
                                                "containers": [
                                                    {
                                                        "name": "node",
                                                        "volumeMounts": [
                                                            {
                                                                "name": "checkpoint-storage",
                                                                "mountPath": "/mnt/kubeflow-checkpoints",
                                                            }
                                                        ],
                                                    }
                                                ],
                                            }
                                        }
                                    }
                                },
                            }
                        ]
                    }
                }
            },
        }
    ]

    result = apply_speculator_sidecar_overrides(trainer, existing)

    assert len(result) == 1
    pod_spec = result[0]["trainingRuntimeSpec"]["template"]["spec"]["replicatedJobs"][0][
        "template"
    ]["spec"]["template"]["spec"]
    assert len(pod_spec["volumes"]) == 2
    assert len(pod_spec["containers"]) == 1
    assert len(pod_spec["initContainers"]) == 1
    assert pod_spec["initContainers"][0]["name"] == "vllm-sidecar"
    assert {"name": "vllm-shm", "mountPath": "/dev/shm"} in pod_spec["initContainers"][0][
        "volumeMounts"
    ]

    print("test execution complete")


def test_data_only_script_uses_sidecar_endpoint():
    """Test DATA_ONLY script renders sidecar endpoint."""
    print("Executing test: DATA_ONLY script uses sidecar endpoint")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "http://localhost:8234/v1" in script
    assert "gpu_memory_utilization" not in script
    assert "vllm_gpu_count" not in script

    print("test execution complete")


def test_data_only_script_resolves_pvc_verifier_model():
    """Test that pvc:// verifier_model is resolved to local path in rendered script."""
    print("Executing test: DATA_ONLY script resolves pvc:// verifier_model")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="pvc://shared/models/meta-llama/Llama-3.1-8B-Instruct",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://shared/datagen_output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert (
        "verifier_model='/mnt/kubeflow-checkpoints/models/meta-llama/Llama-3.1-8B-Instruct'"
        in script
    )
    assert "pvc://" not in script

    print("test execution complete")


def test_verifier_model_hf_id_auto_detects_target_layer_ids():
    """Test that HF model ID triggers AutoConfig to compute target_layer_ids."""
    print("Executing test: HF verifier_model auto-detects target_layer_ids")

    import sys
    from unittest.mock import MagicMock

    mock_model_config = MagicMock()
    mock_model_config.num_hidden_layers = 36
    mock_model_config.text_config = mock_model_config
    del mock_model_config.text_config

    mock_auto_config = MagicMock()
    mock_auto_config.from_pretrained.return_value = mock_model_config

    mock_transformers = MagicMock()
    mock_transformers.AutoConfig = mock_auto_config

    sys.modules["transformers"] = mock_transformers
    try:
        trainer = SpeculativeDecodingTrainer(
            verifier_model="meta-llama/Llama-3.1-8B-Instruct",
            mode=SpeculatorMode.DATA_ONLY,
            vllm_resources={"nvidia.com/gpu": 1},
            training_resources={"nvidia.com/gpu": 1},
            dataset_name="ultrachat",
            output_dir="pvc://shared/datagen_output",
        )
    finally:
        del sys.modules["transformers"]

    assert trainer.config is not None
    assert trainer.config.target_layer_ids == [2, 18, 33, 36]

    script = _render_speculator_training_script(trainer)
    assert "verifier_model='meta-llama/Llama-3.1-8B-Instruct'" in script

    print("test execution complete")


def test_verifier_model_invalid_id_fails_autoconfig():
    """Test that invalid verifier_model raises ValueError with clear message."""
    print("Executing test: invalid verifier_model fails AutoConfig")

    import sys
    from unittest.mock import MagicMock

    mock_auto_config = MagicMock()
    mock_auto_config.from_pretrained.side_effect = OSError(
        "not-a-real-model is not a local folder and is not a valid model identifier"
    )

    mock_transformers = MagicMock()
    mock_transformers.AutoConfig = mock_auto_config

    sys.modules["transformers"] = mock_transformers
    try:
        with pytest.raises(ValueError, match="is not a valid HuggingFace model ID"):
            SpeculativeDecodingTrainer(
                verifier_model="not-a-real-model",
                mode=SpeculatorMode.DATA_ONLY,
                vllm_resources={"nvidia.com/gpu": 1},
                training_resources={"nvidia.com/gpu": 1},
                dataset_name="ultrachat",
                output_dir="pvc://shared/datagen_output",
            )
    finally:
        del sys.modules["transformers"]

    print("test execution complete")


def test_sidecar_overrides_resolves_pvc_verifier_model():
    """Test that pvc:// verifier_model is resolved in sidecar env var."""
    print("Executing test: sidecar resolves pvc:// verifier_model")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="pvc://shared/models/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://shared/datagen_output",
        config=SpeculatorConfig(target_layer_ids=[2, 18, 33, 35]),
    )

    result = apply_speculator_sidecar_overrides(trainer, [])

    pod_spec = result[0]["trainingRuntimeSpec"]["template"]["spec"]["replicatedJobs"][0][
        "template"
    ]["spec"]["template"]["spec"]
    sidecar = pod_spec["initContainers"][0]
    env_dict = {e["name"]: e["value"] for e in sidecar["env"]}
    assert env_dict["SPECULATOR_VERIFIER_MODEL"] == "/mnt/kubeflow-checkpoints/models/Qwen3-8B"

    print("test execution complete")


def test_sidecar_overrides_passes_target_layer_ids():
    """Test that target_layer_ids is passed as SPECULATOR_TARGET_LAYER_IDS env var."""
    print("Executing test: sidecar passes target_layer_ids")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="pvc://shared/models/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://shared/datagen_output",
        config=SpeculatorConfig(target_layer_ids=[2, 18, 33, 35]),
    )

    result = apply_speculator_sidecar_overrides(trainer, [])

    pod_spec = result[0]["trainingRuntimeSpec"]["template"]["spec"]["replicatedJobs"][0][
        "template"
    ]["spec"]["template"]["spec"]
    sidecar = pod_spec["initContainers"][0]
    env_dict = {e["name"]: e["value"] for e in sidecar["env"]}
    assert env_dict["SPECULATOR_TARGET_LAYER_IDS"] == "2,18,33,35"

    print("test execution complete")


def test_train_only_script_resolves_pvc_data_path():
    """Test that TRAIN_ONLY script resolves pvc:// data_path to local mount."""
    print("Executing test: TRAIN_ONLY resolves pvc:// data_path")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://shared/hidden_states",
        data_path="pvc://shared/arrow_dataset",
        output_dir="pvc://shared/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "data_path='/mnt/kubeflow-checkpoints/arrow_dataset'" in script

    print("test execution complete")


def test_train_only_script_passes_draft_vocab_size():
    """Test that TRAIN_ONLY script passes draft_vocab_size."""
    print("Executing test: TRAIN_ONLY passes draft_vocab_size")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        draft_vocab_size=8192,
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "draft_vocab_size=8192" in script

    print("test execution complete")


def test_train_only_script_draft_vocab_size_none_by_default():
    """Test that draft_vocab_size defaults to None in rendered script."""
    print("Executing test: draft_vocab_size defaults to None")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "draft_vocab_size=None" in script

    print("test execution complete")


def test_train_only_script_contains_vocab_mapping_logic():
    """Test that TRAIN_ONLY script contains vocab mapping imports and logic."""
    print("Executing test: TRAIN_ONLY contains vocab mapping logic")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(
            target_layer_ids=[2, 16, 29, 31],
            training_kwargs=SpeculatorsKwargs(gradient_checkpointing=True),
        ),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "build_vocab_mappings_from_distribution" in script
    assert "d2t_path = Path(data_path)" in script
    assert "t2d_path = Path(data_path)" in script
    assert "if token_freq_path.exists():" in script
    assert "Using full verifier vocabulary" in script
    assert "resolved_draft_vocab = target_vocab_size" in script
    assert '"d2t": d2t' in script
    assert '"t2d": t2d' in script
    assert "training_kwargs={'gradient_checkpointing': True}" in script
    assert "trainer_config_kwargs.update(trainer_overrides)" in script

    print("test execution complete")


# =============================================================================
# ONLINE mode tests
# =============================================================================


def test_online_mode_valid():
    """Test that ONLINE mode with required fields succeeds."""
    print("Executing test: ONLINE mode valid configuration")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.ONLINE,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        training_resources={"nvidia.com/gpu": 2},
        vllm_resources={"nvidia.com/gpu": 2},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    assert trainer.mode == SpeculatorMode.ONLINE
    assert trainer.dataset_name == "ultrachat"
    assert trainer.output_dir == "pvc://test-pvc/output"

    print("test execution complete")


def test_online_mode_requires_dataset_name():
    """Test that ONLINE mode requires dataset_name."""
    print("Executing test: ONLINE mode requires dataset_name")

    with pytest.raises(ValueError, match="dataset_name is required for ONLINE mode"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.ONLINE,
            output_dir="pvc://test-pvc/output",
            training_resources={"nvidia.com/gpu": 2},
            vllm_resources={"nvidia.com/gpu": 1},
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )

    print("test execution complete")


def test_online_mode_rejects_vllm_endpoint():
    """Test that ONLINE mode rejects vllm_endpoint (uses sidecar instead)."""
    print("Executing test: ONLINE mode rejects vllm_endpoint")

    with pytest.raises(
        ValueError, match="vllm_endpoint.*is only supported in OFFLINE and DATA_ONLY"
    ):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.ONLINE,
            dataset_name="ultrachat",
            output_dir="pvc://test-pvc/output",
            vllm_endpoint="http://vllm-svc:8000/v1",
            training_resources={"nvidia.com/gpu": 2},
            vllm_resources={"nvidia.com/gpu": 1},
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )

    print("test execution complete")


def test_online_mode_allows_regenerate_responses():
    """Test that ONLINE mode accepts regenerate_responses."""
    print("Executing test: ONLINE mode allows regenerate_responses")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.ONLINE,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        regenerate_responses=True,
        training_resources={"nvidia.com/gpu": 2},
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    assert trainer.regenerate_responses is True

    print("test execution complete")


def test_online_mode_allows_max_samples():
    """Test that ONLINE mode allows max_samples."""
    print("Executing test: ONLINE mode allows max_samples")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.ONLINE,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        max_samples=1000,
        training_resources={"nvidia.com/gpu": 2},
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    assert trainer.max_samples == 1000

    print("test execution complete")


def test_online_mode_rejects_max_samples_in_train_only():
    """Test that TRAIN_ONLY mode rejects max_samples."""
    print("Executing test: TRAIN_ONLY rejects max_samples")

    with pytest.raises(ValueError, match="max_samples is only supported in"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/arrow_dataset",
            output_dir="pvc://test-pvc/output",
            training_resources={"nvidia.com/gpu": 2},
            max_samples=1000,
            config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
        )

    print("test execution complete")


def test_online_renders_correct_script():
    """Test that ONLINE generates script with _speculator_online call."""
    print("Executing test: ONLINE renders correct script")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.ONLINE,
        dataset_name="ultrachat",
        output_dir="pvc://shared/output",
        training_resources={"nvidia.com/gpu": 2},
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)

    assert "_speculator_online(" in script
    assert "_speculator_data_only(" not in script
    assert "_speculator_train_only(" not in script
    assert "verifier_model='Qwen/Qwen3-8B'" in script
    assert "dataset_name='ultrachat'" in script
    assert "output_dir='/mnt/kubeflow-checkpoints/output'" in script
    assert "vllm_endpoint='http://localhost:8234/v1'" in script

    print("test execution complete")


def test_online_script_uses_on_missing_generate():
    """Test that ONLINE script uses ArrowDataset with on_missing='generate'."""
    print("Executing test: ONLINE script uses on_missing generate")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.ONLINE,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        training_resources={"nvidia.com/gpu": 2},
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(
            target_layer_ids=[2, 16, 29, 31],
            preprocessing_kwargs=SpeculatorsKwargs(request_timeout=300),
            training_kwargs=SpeculatorsKwargs(train_data_ratio=0.99),
        ),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "", "exec")

    val_dataset_start = script.index("    val_dataset = ArrowDataset(")
    val_dataset_end = script.index("    world_size =", val_dataset_start)
    val_dataset_block = script[val_dataset_start:val_dataset_end]
    val_sampler_start = script.index("    val_sampler = DistributedSampler(")
    val_sampler_end = script.index("    train_loader =", val_sampler_start)
    val_sampler_block = script[val_sampler_start:val_sampler_end]

    assert 'on_missing="generate"' in val_dataset_block
    assert "request_timeout=request_timeout" in val_dataset_block
    assert 'preprocessing_options.pop("request_timeout", 120.0)' in script
    assert "DistributedSampler" in script
    assert "train_ratio=train_data_ratio" in val_dataset_block
    assert 'train_data_ratio = extra_kwargs.pop("train_data_ratio", 0.9)' in script
    assert 'split="val"' in val_dataset_block
    assert "val_sampler = DistributedSampler(" in val_sampler_block
    assert "shuffle=False" in val_sampler_block
    assert "val_loader = DataLoader(" in script
    assert "trainer = Trainer(model, config, train_loader, val_loader)" in script
    assert "data_generation_offline" not in script

    print("test execution complete")


def test_online_script_no_datagen_embedded():
    """Test that ONLINE uses packaged regeneration without embedded scripts."""

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.ONLINE,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        training_resources={"nvidia.com/gpu": 2},
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)

    assert "_DATAGEN_SCRIPT_B64" not in script
    assert "_REGEN_SCRIPT_B64" not in script
    assert '"generate-offline-data"' not in script
    assert '"regenerate-responses"' in script

    print("test execution complete")


def test_online_script_contains_vllm_health_check():
    """Test that ONLINE script contains vLLM sidecar health check."""
    print("Executing test: ONLINE script contains vLLM health check")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.ONLINE,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        training_resources={"nvidia.com/gpu": 2},
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)

    assert "health" in script
    assert "vLLM server is ready" in script

    print("test execution complete")


def test_online_script_contains_preprocessing():
    """Test that ONLINE script contains preprocessing step."""
    print("Executing test: ONLINE script contains preprocessing")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.ONLINE,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        training_resources={"nvidia.com/gpu": 2},
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(
            target_layer_ids=[2, 16, 29, 31],
            preprocessing_kwargs=SpeculatorsKwargs(
                skip_token_freq=False,
                minimum_valid_tokens=12,
            ),
            training_kwargs=SpeculatorsKwargs(optimizer="muon"),
        ),
    )

    script = _render_speculator_training_script(trainer)

    assert "load_and_preprocess_dataset" in script
    assert "token_freq" in script
    assert "save_to_disk" in script
    assert "preprocessing_kwargs={'skip_token_freq': False, 'minimum_valid_tokens': 12}" in script
    assert "training_kwargs={'optimizer': 'muon'}" in script
    assert "preprocess_kwargs = dict(preprocessing_kwargs or {})" in script
    assert "preprocess_kwargs.update(" in script
    assert 'preprocess_kwargs["token_freq_path"]' in script
    assert "trainer_config_kwargs.update(trainer_overrides)" in script
    preprocess_start = script.index("def _preprocess_dataset(")
    preprocess_end = script.index("\ndef _setup_eagle3_model(", preprocess_start)
    preprocess_code = script[preprocess_start:preprocess_end]
    assert 'preprocess_kwargs.get("skip_token_freq", True)' in preprocess_code
    assert (
        'preprocess_kwargs["token_freq_path"] = os.path.join(data_dir, "token_freq.pt")'
        in preprocess_code
    )

    print("test execution complete")


def test_online_script_contains_model_setup():
    """Test that ONLINE script contains model setup with vocab mappings."""
    print("Executing test: ONLINE script contains model setup")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.ONLINE,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        training_resources={"nvidia.com/gpu": 2},
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)

    assert "Eagle3DraftModel" in script
    assert "build_vocab_mappings_from_distribution" in script
    assert "AutoConfig" in script
    assert "Trainer" in script
    assert "TrainerConfig" in script
    assert "run_training" in script

    print("test execution complete")


def test_online_crd_uses_torchrun():
    """Test that ONLINE mode CRD uses TORCH_COMMAND (torchrun)."""
    print("Executing test: ONLINE CRD uses torchrun")

    runtime = types.Runtime(
        name="test-runtime",
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="pytorch",
            image="registry.redhat.io/rhaii/cuda-ubi9:3.5",
        ),
    )

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.ONLINE,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        training_resources={"nvidia.com/gpu": 2},
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    get_trainer_cr_from_speculator_trainer(runtime, trainer)

    assert runtime.trainer.command == constants.TORCH_COMMAND

    print("test execution complete")


def test_online_crd_has_gpu_resources():
    """Test that ONLINE mode CRD includes GPU resources."""
    print("Executing test: ONLINE CRD has GPU resources")

    runtime = types.Runtime(
        name="test-runtime",
        trainer=types.RuntimeTrainer(
            trainer_type=types.TrainerType.CUSTOM_TRAINER,
            framework="pytorch",
            image="registry.redhat.io/rhaii/cuda-ubi9:3.5",
        ),
    )

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.ONLINE,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        training_resources={"nvidia.com/gpu": 2},
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    trainer_crd = get_trainer_cr_from_speculator_trainer(runtime, trainer)

    assert trainer_crd.resources_per_node is not None

    print("test execution complete")


def test_online_sidecar_overrides():
    """Test that ONLINE mode gets sidecar overrides (same as DATA_ONLY)."""
    print("Executing test: ONLINE sidecar overrides")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.ONLINE,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        training_resources={"nvidia.com/gpu": 2},
        vllm_resources={"nvidia.com/gpu": 2},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    result = apply_speculator_sidecar_overrides(trainer, [])

    pod_spec = result[0]["trainingRuntimeSpec"]["template"]["spec"]["replicatedJobs"][0][
        "template"
    ]["spec"]["template"]["spec"]
    sidecar = pod_spec["initContainers"][0]
    env_dict = {e["name"]: e["value"] for e in sidecar["env"]}

    assert env_dict["SPECULATOR_VERIFIER_MODEL"] == "Qwen/Qwen3-8B"
    assert env_dict["SPECULATOR_TARGET_LAYER_IDS"] == "2,16,29,31"
    assert env_dict["SPECULATOR_VLLM_GPU_COUNT"] == "2"
    assert "SPECULATOR_HS_PATH" in env_dict

    print("test execution complete")


def test_online_progression_tracking():
    """Test that ONLINE mode uses training-only progression (scale=100, offset=0)."""
    print("Executing test: ONLINE progression tracking")

    apply_fn, _, handler_class, _, _ = _create_speculator_progression_instrumentation(
        metrics_port=28080,
        mode="online",
        num_epochs=3,
    )

    handler = handler_class.__new__(handler_class)
    progress = handler._get_progress()

    assert progress["progressPercentage"] is not None or progress["progressPercentage"] == 0

    print("test execution complete")


def test_online_script_passes_max_samples():
    """Test that ONLINE script passes max_samples to the function call."""
    print("Executing test: ONLINE script passes max_samples")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.ONLINE,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        max_samples=500,
        training_resources={"nvidia.com/gpu": 2},
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)

    assert "max_samples=500" in script

    print("test execution complete")


def test_online_script_passes_target_layer_ids():
    """Test that ONLINE script passes target_layer_ids to the function call."""
    print("Executing test: ONLINE script passes target_layer_ids")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.ONLINE,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        training_resources={"nvidia.com/gpu": 2},
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)

    assert "target_layer_ids=[2, 16, 29, 31]" in script

    print("test execution complete")


def test_offline_script_with_hidden_states_path():
    """Test that OFFLINE script passes hidden_states_path when set."""
    print("Executing test: OFFLINE script with hidden_states_path")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="pvc://shared/speculator/models/Qwen3-8B",
        mode=SpeculatorMode.OFFLINE,
        dataset_name="ultrachat",
        output_dir="pvc://shared/speculator/output",
        vllm_endpoint="http://vllm-svc:8000/v1",
        hidden_states_path="pvc://shared/offline_output/hidden_states",
        training_resources={"nvidia.com/gpu": 2},
        config=SpeculatorConfig(
            target_layer_ids=[2, 18, 33, 35],
            preprocessing_kwargs=SpeculatorsKwargs(skip_token_freq=False),
            training_kwargs=SpeculatorsKwargs(optimizer="muon"),
        ),
    )

    script = _render_speculator_training_script(trainer)

    assert (
        script.count("hidden_states_path='/mnt/kubeflow-checkpoints/offline_output/hidden_states'")
        == 2
    )
    assert "preprocessing_kwargs={'skip_token_freq': False}" in script
    assert "training_kwargs={'optimizer': 'muon'}" in script
    print("test execution complete")


def test_offline_requires_hidden_states_path():
    """Test that OFFLINE mode requires hidden_states_path."""
    print("Executing test: OFFLINE mode requires hidden_states_path")

    with pytest.raises(ValueError, match="hidden_states_path is required for OFFLINE"):
        SpeculativeDecodingTrainer(
            verifier_model="pvc://shared/speculator/models/Qwen3-8B",
            mode=SpeculatorMode.OFFLINE,
            dataset_name="ultrachat",
            output_dir="pvc://shared/speculator/output",
            vllm_endpoint="http://vllm-svc:8000/v1",
            training_resources={"nvidia.com/gpu": 2},
            config=SpeculatorConfig(target_layer_ids=[2, 18, 33, 35]),
        )

    print("test execution complete")


def test_offline_script_passes_trainer_hidden_states_dir():
    """Pass the Trainer-visible PVC path to remap server-returned file names."""
    print("Executing test: OFFLINE passes Trainer-visible hidden states path")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="pvc://shared/speculator/models/Qwen3-8B",
        mode=SpeculatorMode.OFFLINE,
        dataset_name="ultrachat",
        output_dir="pvc://shared/speculator/output",
        vllm_endpoint="http://vllm-svc:8000/v1",
        hidden_states_path="pvc://shared/offline_output/hidden_states",
        training_resources={"nvidia.com/gpu": 2},
        config=SpeculatorConfig(target_layer_ids=[2, 18, 33, 35]),
    )

    script = _render_speculator_training_script(trainer)

    assert "if hidden_states_path:" in script
    assert "hidden_states_dir = hidden_states_path or os.path.join" in script
    assert '"--output"' in script
    assert 'datagen_cmd.extend(["--hidden-states-dir", hidden_states_path])' in script

    print("test execution complete")


def test_vllm_readiness_timeout_minutes_default():
    """Test that script contains default vllm_readiness_timeout_minutes=60."""
    print("Executing test: default vllm_readiness_timeout_minutes")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "vllm_readiness_timeout_minutes=60" in script

    print("test execution complete")


def test_vllm_readiness_timeout_minutes_custom_value():
    """Test that custom vllm_readiness_timeout_minutes renders correctly."""
    print("Executing test: custom vllm_readiness_timeout_minutes")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        vllm_resources={"nvidia.com/gpu": 1},
        training_resources={"nvidia.com/gpu": 1},
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        vllm_readiness_timeout_minutes=120,
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "vllm_readiness_timeout_minutes=120" in script
    assert "vllm_readiness_timeout_minutes=60" not in script

    print("test execution complete")


def test_data_only_with_vllm_endpoint_valid():
    """Test that DATA_ONLY accepts vllm_endpoint with required params."""
    print("Executing test: DATA_ONLY with vllm_endpoint valid")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="pvc://shared/models/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        dataset_name="ultrachat",
        output_dir="pvc://shared/output",
        vllm_endpoint="http://vllm-svc:8000/v1",
        hidden_states_path="pvc://shared/output/hidden_states",
        config=SpeculatorConfig(target_layer_ids=[2, 18, 33, 35]),
    )

    assert trainer.vllm_endpoint == "http://vllm-svc:8000/v1"

    print("test execution complete")


def test_data_only_with_vllm_endpoint_requires_hidden_states_path():
    """Test that DATA_ONLY with vllm_endpoint requires hidden_states_path."""
    print("Executing test: DATA_ONLY vllm_endpoint requires hidden_states_path")

    with pytest.raises(ValueError, match="hidden_states_path is required"):
        SpeculativeDecodingTrainer(
            verifier_model="pvc://shared/models/Qwen3-8B",
            mode=SpeculatorMode.DATA_ONLY,
            dataset_name="ultrachat",
            output_dir="pvc://shared/output",
            vllm_endpoint="http://vllm-svc:8000/v1",
            config=SpeculatorConfig(target_layer_ids=[2, 18, 33, 35]),
        )

    print("test execution complete")


def test_data_only_with_vllm_endpoint_requires_pvc_verifier_model():
    """Test that DATA_ONLY with vllm_endpoint requires PVC verifier_model."""
    print("Executing test: DATA_ONLY vllm_endpoint requires PVC verifier_model")

    with pytest.raises(ValueError, match="verifier_model must be a PVC URI"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.DATA_ONLY,
            dataset_name="ultrachat",
            output_dir="pvc://shared/output",
            vllm_endpoint="http://vllm-svc:8000/v1",
            hidden_states_path="pvc://shared/output/hidden_states",
            config=SpeculatorConfig(target_layer_ids=[2, 18, 33, 35]),
        )

    print("test execution complete")


def test_data_only_with_vllm_endpoint_requires_target_layer_ids():
    """Test that DATA_ONLY with vllm_endpoint requires target_layer_ids."""
    print("Executing test: DATA_ONLY vllm_endpoint requires target_layer_ids")

    with pytest.raises(ValueError, match="config.target_layer_ids is required"):
        SpeculativeDecodingTrainer(
            verifier_model="pvc://shared/models/Qwen3-8B",
            mode=SpeculatorMode.DATA_ONLY,
            dataset_name="ultrachat",
            output_dir="pvc://shared/output",
            vllm_endpoint="http://vllm-svc:8000/v1",
            hidden_states_path="pvc://shared/output/hidden_states",
        )

    print("test execution complete")


def test_data_only_with_vllm_endpoint_rejects_vllm_resources():
    """Test that DATA_ONLY with vllm_endpoint rejects vllm_resources."""
    print("Executing test: DATA_ONLY vllm_endpoint rejects vllm_resources")

    with pytest.raises(ValueError, match="vllm_resources cannot be used with vllm_endpoint"):
        SpeculativeDecodingTrainer(
            verifier_model="pvc://shared/models/Qwen3-8B",
            mode=SpeculatorMode.DATA_ONLY,
            dataset_name="ultrachat",
            output_dir="pvc://shared/output",
            vllm_endpoint="http://vllm-svc:8000/v1",
            hidden_states_path="pvc://shared/output/hidden_states",
            vllm_resources={"nvidia.com/gpu": 1},
            config=SpeculatorConfig(target_layer_ids=[2, 18, 33, 35]),
        )

    print("test execution complete")


def test_data_only_with_vllm_endpoint_script_uses_external_endpoint():
    """Test that DATA_ONLY with vllm_endpoint renders external endpoint in script."""
    print("Executing test: DATA_ONLY vllm_endpoint script uses external endpoint")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="pvc://shared/models/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        dataset_name="ultrachat",
        output_dir="pvc://shared/output",
        vllm_endpoint="http://vllm-svc:8000/v1",
        hidden_states_path="pvc://shared/output/hidden_states",
        config=SpeculatorConfig(target_layer_ids=[2, 18, 33, 35]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "vllm_endpoint='http://vllm-svc:8000/v1'" in script
    assert "vllm_endpoint='http://localhost:8234/v1'" not in script

    print("test execution complete")


def test_data_only_with_vllm_endpoint_script_has_hidden_states_path():
    """Test that DATA_ONLY with vllm_endpoint passes hidden_states_path in script."""
    print("Executing test: DATA_ONLY vllm_endpoint script has hidden_states_path")

    trainer = SpeculativeDecodingTrainer(
        verifier_model="pvc://shared/models/Qwen3-8B",
        mode=SpeculatorMode.DATA_ONLY,
        dataset_name="ultrachat",
        output_dir="pvc://shared/output",
        vllm_endpoint="http://vllm-svc:8000/v1",
        hidden_states_path="pvc://shared/output/hidden_states",
        config=SpeculatorConfig(target_layer_ids=[2, 18, 33, 35]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "hidden_states_path='/mnt/kubeflow-checkpoints/output/hidden_states'" in script

    print("test execution complete")


@pytest.mark.parametrize(
    "speculator_type",
    [SpeculatorType.DFLASH, SpeculatorType.DFLASH2, SpeculatorType.DSPARK],
    ids=lambda t: t.value,
)
def test_dflash_family_types_supported(speculator_type):
    """DFlash, DFlash2, and DSpark are supported speculator_type choices."""
    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        speculator_type=speculator_type,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    assert trainer.speculator_type == speculator_type

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert f"speculator_type={speculator_type.value!r}" in script
    assert "def _setup_eagle3_model(" in script
    assert '"eagle3": ("speculators.models.eagle3.core", "Eagle3DraftModel")' in script
    assert '"dflash": ("speculators.models.dflash.core", "DFlashDraftModel")' in script
    assert '"dflash2": ("speculators.models.dflash2.core", "DFlash2DraftModel")' in script
    assert '"dspark": ("speculators.models.dspark.core", "DSparkDraftModel")' in script


@pytest.mark.parametrize(
    "speculator_type",
    [SpeculatorType.DFLASH, SpeculatorType.DFLASH2, SpeculatorType.DSPARK],
    ids=lambda t: t.value,
)
def test_dflash_family_resolves_mask_token_id(speculator_type):
    """DFlash-family forward() requires mask_token_id; the SDK must resolve it
    the same way the upstream CLI does, since the model raises if it is unset.
    """
    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        speculator_type=speculator_type,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "from speculators.train.utils import resolve_mask_token_id" in script
    assert 'from_training_kwargs["mask_token_id"] = resolve_mask_token_id(' in script


def test_eagle3_skips_mask_token_id_resolution():
    """Eagle3 doesn't mask inputs, so resolving mask_token_id for it would just
    load a tokenizer for no reason.
    """
    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        speculator_type=SpeculatorType.EAGLE3,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)

    assert 'if speculator_type in ("dflash", "dflash2", "dspark"):' in script


def test_speculator_type_unsupported_rejected():
    """Only EAGLE3, DFLASH, DFLASH2, and DSPARK are currently supported."""

    class _FakeSpeculatorType:
        value = "mtp"

    with pytest.raises(NotImplementedError, match="Currently supported types"):
        SpeculativeDecodingTrainer(
            verifier_model="Qwen/Qwen3-8B",
            mode=SpeculatorMode.TRAIN_ONLY,
            speculator_type=_FakeSpeculatorType(),
            training_resources={"nvidia.com/gpu": 1},
            hidden_states_path="pvc://test-pvc/hidden_states",
            data_path="pvc://test-pvc/arrow_dataset",
            output_dir="pvc://test-pvc/output",
        )


def test_training_kwargs_routes_between_model_and_trainer_config():
    """training_kwargs keys are routed to from_training_args/get_trainer_kwargs
    (model-level) or TrainerConfig (trainer-level) based on TrainerConfig._fields,
    so DFlash-family hyperparameters (e.g. block_size) never hit TrainerConfig's
    strict constructor.
    """
    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        speculator_type=SpeculatorType.DFLASH,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(
            target_layer_ids=[2, 16, 29, 31],
            training_kwargs=SpeculatorsKwargs(
                block_size=16, optimizer="muon", train_data_ratio=0.99
            ),
        ),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert (
        "training_kwargs={'block_size': 16, 'optimizer': 'muon', 'train_data_ratio': 0.99}"
        in script
    )
    assert 'train_data_ratio = extra_kwargs.pop("train_data_ratio", 0.9)' in script
    assert "train_ratio=train_data_ratio" in script
    assert (
        "trainer_overrides = {k: v for k, v in extra_kwargs.items() if k in TrainerConfig._fields}"
        in script
    )
    assert "model_kwargs=extra_kwargs" in script
    assert "model_trainer_kwargs.update(extra_kwargs)" in script
    assert "trainer_config_kwargs.update(trainer_overrides)" in script


@pytest.mark.parametrize("speculator_type", ["dflash", "dflash2", "dspark"])
def test_update_draft_config_for_inference_dflash_key(tmp_path, speculator_type):
    """DFlash-family configs use 'aux_hidden_state_layer_ids', not the Eagle3 key."""
    draft_path = tmp_path / "0"
    draft_path.mkdir()
    draft_config_path = draft_path / "config.json"
    draft_config_path.write_text(json.dumps({"aux_hidden_state_layer_ids": [2, 16, 29, 31]}))

    _update_draft_config_for_inference(
        str(tmp_path),
        target_hidden_size=1024,
        speculator_type=speculator_type,
        target_layer_ids=[2, 16, 29, 31],
    )

    draft_config = json.loads(draft_config_path.read_text())
    assert draft_config["aux_hidden_state_layer_ids"] == [2, 16, 29]
    assert draft_config["target_hidden_size"] == 1024
    assert "eagle_aux_hidden_state_layer_ids" not in draft_config


def test_update_draft_config_for_inference_custom_layer_count(tmp_path):
    """A non-default layer count (e.g. a 5-layer DFlash2/DSpark recipe) trims correctly.

    The trim must drop exactly one trailing layer regardless of how many
    auxiliary layers were configured, not assume the 3-auxiliary-layer default.
    """
    draft_path = tmp_path / "0"
    draft_path.mkdir()
    draft_config_path = draft_path / "config.json"
    draft_config_path.write_text(
        json.dumps({"aux_hidden_state_layer_ids": [2, 10, 18, 26, 34, 36]})
    )

    _update_draft_config_for_inference(
        str(tmp_path),
        target_hidden_size=1024,
        speculator_type="dflash2",
        target_layer_ids=[2, 10, 18, 26, 34, 36],
    )

    draft_config = json.loads(draft_config_path.read_text())
    assert draft_config["aux_hidden_state_layer_ids"] == [2, 10, 18, 26, 34]
    assert draft_config["target_hidden_size"] == 1024


def test_train_only_script_uses_speculators_data_and_distributed_apis():
    """TRAIN_ONLY renders the Speculators data and distributed APIs."""
    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=SpeculatorMode.TRAIN_ONLY,
        training_resources={"nvidia.com/gpu": 1},
        hidden_states_path="pvc://test-pvc/hidden_states",
        data_path="pvc://test-pvc/arrow_dataset",
        output_dir="pvc://test-pvc/output",
        config=SpeculatorConfig(norm_before_fc=True, target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "from hs_connectors import FileTransfer" in script
    assert "from speculators.train.data import ArrowDataset, CollateFn" in script
    assert "noise_transforms" not in script
    assert "AddUniformNoise" not in script
    assert "FileTransfer(Path(hidden_states_path))" in script
    assert "train_ratio=train_data_ratio" in script
    assert 'split="train"' in script
    assert 'split="val"' in script
    assert "num_target_layers=len(target_layer_ids) - 1" in script
    assert "preprocess=preprocess_fn" in script
    assert 'if speculator_type == "eagle3":' in script
    assert "from speculators.models.eagle3.data import shift_batch" in script
    assert "preprocess_fn = shift_batch" in script
    assert "maybe_setup_distributed()" in script
    assert "create_collate_fn" not in script
    assert "type(model).get_trainer_kwargs(" in script
    assert '"loss_fn": "kl_div"' in script
    assert '"loss_implementation": "fused"' in script
    assert '"train_call_kwargs": train_call_kwargs' in script
    assert '"val_call_kwargs": val_call_kwargs' in script
    assert "training_kwargs={}" in script
    assert 'from_training_kwargs["target_layer_ids"] = target_layer_ids[:-1]' in script
    assert "correct_in_features" not in script
    assert "norm_before_fc=True" in script

    trainer_config_start = script.index("trainer_config_kwargs = {")
    trainer_config_end = script.index(
        "config = TrainerConfig(**trainer_config_kwargs)", trainer_config_start
    )
    trainer_config_block = script[trainer_config_start:trainer_config_end]
    assert "is_distributed=" not in trainer_config_block
    assert "local_rank=" not in trainer_config_block


def test_eagle3_model_receives_only_auxiliary_layer_ids(tmp_path, monkeypatch):
    """The verifier target layer isn't part of Eagle3's normalized model input."""
    import sys
    from types import ModuleType, SimpleNamespace

    captured_kwargs = {}

    class FakeAutoConfig:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return SimpleNamespace(
                vocab_size=16,
                hidden_size=8,
                num_hidden_layers=32,
                layer_types=[],
            )

    class FakeEagle3DraftModel:
        @classmethod
        def from_training_args(cls, verifier_config, **kwargs):
            captured_kwargs.update(kwargs)
            return object()

    package_names = (
        "speculators",
        "speculators.models",
        "speculators.models.eagle3",
        "speculators.train",
    )
    for package_name in package_names:
        package = ModuleType(package_name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, package_name, package)

    eagle3_module = ModuleType("speculators.models.eagle3.core")
    eagle3_module.Eagle3DraftModel = FakeEagle3DraftModel
    monkeypatch.setitem(sys.modules, "speculators.models.eagle3.core", eagle3_module)

    vocab_mapping_module = ModuleType("speculators.train.vocab_mapping")

    def unexpected_vocab_mapping(**kwargs):
        raise AssertionError("vocab mapping should not be built without token frequencies")

    vocab_mapping_module.build_vocab_mappings_from_distribution = unexpected_vocab_mapping
    monkeypatch.setitem(sys.modules, "speculators.train.vocab_mapping", vocab_mapping_module)

    numpy_module = ModuleType("numpy")
    torch_module = ModuleType("torch")
    transformers_module = ModuleType("transformers")
    transformers_module.AutoConfig = FakeAutoConfig
    monkeypatch.setitem(sys.modules, "numpy", numpy_module)
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.setitem(sys.modules, "transformers", transformers_module)

    target_layer_ids = [2, 16, 29, 31]
    _setup_eagle3_model(
        speculator_type="eagle3",
        verifier_model="Qwen/Qwen3-8B",
        data_path=str(tmp_path),
        norm_before_fc=True,
        target_layer_ids=target_layer_ids,
    )

    assert captured_kwargs["target_layer_ids"] == [2, 16, 29]
    assert captured_kwargs["norm_before_fc"] is True
    assert target_layer_ids == [2, 16, 29, 31]


@pytest.mark.parametrize(
    "mode",
    [SpeculatorMode.DATA_ONLY, SpeculatorMode.ONLINE],
    ids=lambda mode: mode.value,
)
def test_data_preprocessing_receives_vllm_render_endpoint(mode):
    """DATA_ONLY and ONLINE pass the vLLM base URL to Speculators preprocessing."""
    trainer = SpeculativeDecodingTrainer(
        verifier_model="Qwen/Qwen3-8B",
        mode=mode,
        dataset_name="ultrachat",
        output_dir="pvc://test-pvc/output",
        training_resources={"nvidia.com/gpu": 2} if mode == SpeculatorMode.ONLINE else None,
        vllm_resources={"nvidia.com/gpu": 1},
        config=SpeculatorConfig(target_layer_ids=[2, 16, 29, 31]),
    )

    script = _render_speculator_training_script(trainer)
    compile(script, "<test>", "exec")

    assert "render_endpoint: str | None = None" in script
    assert 'preprocess_kwargs["render_endpoint"] = render_endpoint' in script
    assert "render_endpoint=vllm_base" in script
    if mode == SpeculatorMode.ONLINE:
        assert "preprocess=preprocess_fn" in script
        assert "type(model).get_trainer_kwargs(" in script
    else:
        assert "preprocess=preprocess_fn" not in script
        assert "type(model).get_trainer_kwargs(" not in script
