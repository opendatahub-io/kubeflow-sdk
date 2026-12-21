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

"""SpeculativeDecodingTrainer for custom draft model training via the speculators library.

This module provides the SpeculativeDecodingTrainer and SpeculatorConfig dataclasses
for training speculative decoding draft models (e.g., Eagle3) using the speculators
library. Supports TRAIN_ONLY and DATA_ONLY modes.
"""

from dataclasses import dataclass, field
from enum import Enum
import inspect
import json
import math
import textwrap
from typing import Any

from kubeflow_trainer_api import models

import kubeflow.trainer.backends.kubernetes.utils as k8s_utils
from kubeflow.trainer.constants import constants
from kubeflow.trainer.rhai.constants import PVC_URI_SCHEME
from kubeflow.trainer.rhai.instrumentation.speculator_progression import (
    _create_speculator_progression_instrumentation,
)
from kubeflow.trainer.types import types


class SpeculatorMode(Enum):
    """Training mode for speculator training.

    Args:
        TRAIN_ONLY: Train draft model from pre-extracted hidden states on PVC.
        DATA_ONLY: Extract hidden states from verifier model via managed vLLM sidecar.
        OFFLINE: Extract hidden states via self-managed vLLM endpoint, then train.
        ONLINE: Online training with a custom runtime image that includes all dependencies.
    """

    TRAIN_ONLY = "train_only"
    DATA_ONLY = "data_only"
    OFFLINE = "offline"
    ONLINE = "online"


class SpeculatorType(Enum):
    """Draft model architecture for speculative decoding.

    Args:
        EAGLE3: Eagle3 draft model architecture.
        DFLASH: DFlash draft model architecture.
        DFLASH2: DFlash2 draft model architecture.
        DSPARK: DSpark draft model architecture.
    """

    EAGLE3 = "eagle3"
    DFLASH = "dflash"
    DFLASH2 = "dflash2"
    DSPARK = "dspark"


_SUPPORTED_SPECULATOR_TYPES = {
    SpeculatorType.EAGLE3,
    SpeculatorType.DFLASH,
    SpeculatorType.DFLASH2,
    SpeculatorType.DSPARK,
}

# The injected functions below (_setup_eagle3_model(), etc.) re-declare their own
# model-class/config-key registries as string literals: they run in the training
# container via inspect.getsource() and can't reference the SpeculatorType enum.


_SUPPORTED_DTYPES = {"bfloat16", "float16", "float32"}
_REGEN_SUPPORTED_DATASETS = (
    "sharegpt",
    "ultrachat",
    "gsm8k",
    "magpie",
    "nemotron",
    "open-perfectblend",
    "hermes-fc",
)


@dataclass(init=False)
class VLLMSpeculativeConfig:
    """JSON overrides for the managed vLLM ``--speculative-config`` argument.

    The SDK officially supports the named ``enforce_eager``, ``max_model_len``, and
    ``max_num_seqs`` attributes. Additional speculative-config attributes can be supplied
    through ``**kwargs`` and are forwarded as JSON, but are raw passthrough rather than
    part of the SDK's supported API; their compatibility is not guaranteed. None of these
    values are converted into standalone ``vllm serve`` flags. The SDK does not mirror or
    validate vLLM's version-dependent configuration schema. See the
    `vLLM SpeculativeConfig reference
    <https://docs.vllm.ai/en/stable/api/vllm/config/#vllm.config.SpeculativeConfig>`_.

    ``max_num_seqs`` is included only as a JSON attribute and is not translated to the
    top-level ``--max-num-seqs`` serving flag. Whether vLLM accepts any named or passthrough
    attribute depends on the installed version. For hidden-state extraction,
    ``num_speculative_tokens`` remains fixed at ``1``; a value with that name supplied
    through ``**kwargs`` does not override it. Values must be JSON-serializable when the
    TrainJob is created.

    Args:
        enforce_eager: Optional eager-execution setting.
        max_model_len: Optional maximum model length.
        max_num_seqs: Optional speculative-config attribute; not a serving CLI override.
        **kwargs: Raw speculative-config passthrough attributes, without an SDK support
            or compatibility guarantee. Values retain their JSON types.

    Example:
        from kubeflow.trainer.rhai import SpeculatorConfig, VLLMSpeculativeConfig

        config = SpeculatorConfig(
            target_layer_ids=[0, 7, 14, 27],
            vllm_speculative_config=VLLMSpeculativeConfig(
                enforce_eager=True,
                max_model_len=2048,
                parallel_drafting=False,
            ),
        )
    """

    enforce_eager: bool | None
    max_model_len: int | str | None
    max_num_seqs: int | None
    _kwargs: dict[str, Any] = field(repr=False)

    def __init__(
        self,
        *,
        enforce_eager: bool | None = None,
        max_model_len: int | str | None = None,
        max_num_seqs: int | None = None,
        **kwargs: Any,
    ) -> None:
        self.enforce_eager = enforce_eager
        self.max_model_len = max_model_len
        self.max_num_seqs = max_num_seqs
        self._kwargs = kwargs

    def to_dict(self) -> dict[str, Any]:
        """Return configured values as a JSON object, omitting unset named fields."""
        values: dict[str, Any] = {
            name: value
            for name, value in (
                ("enforce_eager", self.enforce_eager),
                ("max_model_len", self.max_model_len),
                ("max_num_seqs", self.max_num_seqs),
            )
            if value is not None
        }
        values.update(self._kwargs)
        return values


@dataclass(init=False)
class SpeculatorsKwargs:
    """Raw keyword arguments passed through to an upstream Speculators API.

    Accepted option names depend on the installed Speculators version; the SDK does not
    mirror or validate the upstream schema. Values must be JSON-serializable because they
    are embedded in the generated training script.

    Args:
        **kwargs: Raw upstream keyword arguments.

    Example:
        config = SpeculatorConfig(
            preprocessing_kwargs=SpeculatorsKwargs(
                skip_token_freq=False,
                minimum_valid_tokens=12,
            ),
            training_kwargs=SpeculatorsKwargs(optimizer="muon"),
        )
    """

    _kwargs: dict[str, Any] = field(repr=False)

    def __init__(self, **kwargs: Any) -> None:
        try:
            json.dumps(kwargs, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("Speculators kwargs must be JSON-serializable.") from error
        self._kwargs = kwargs

    def to_dict(self) -> dict[str, Any]:
        """Return a copy of the configured upstream keyword arguments."""
        return dict(self._kwargs)


def _merge_speculative_config(defaults: dict[str, Any], overrides: dict[str, Any]) -> None:
    """Recursively merge user overrides into the runtime's extraction config."""
    for name, value in overrides.items():
        if isinstance(value, dict) and isinstance(defaults.get(name), dict):
            _merge_speculative_config(defaults[name], value)
        else:
            defaults[name] = value


@dataclass
class SpeculatorConfig:
    """Advanced configuration for speculator training.

    Args:
        num_layers: Number of draft model layers (default: 1).
        ttt_steps: Test-time training steps (default: 3).
        norm_before_residual: Apply normalization before residual connection (default: True).
        norm_before_fc: Apply normalization before fully-connected layer (default: False).
        embed_requires_grad: Whether embedding layer requires gradients (default: False).
        hidden_states_dtype: PyTorch dtype for hidden states tensors (default: "bfloat16").
            Must match the verifier model's dtype. Supported: "bfloat16", "float16", "float32".
        scheduler_type: Learning rate scheduler type (default: "linear").
            Supported: "linear", "cosine", "none".
        scheduler_warmup_steps: Number of warmup steps for the learning rate scheduler.
            When ``None`` (default), computed as 1% of total training steps.
        scheduler_total_steps: Total number of steps for the learning rate scheduler.
            When ``None`` (default), computed as ``num_epochs * steps_per_epoch``.
        scheduler_num_cosine_cycles: Number of cosine cycles for the cosine scheduler
            (default: 0.5). Only used when ``scheduler_type="cosine"``.
        checkpoint_freq: Checkpoint frequency in epochs (default: 1.0).
        save_best: Save only the best model checkpoint by validation loss (default: False).
        log_freq: Logging frequency in steps (default: 1).
        resume_from_checkpoint: Resume training from an existing checkpoint (default: False).
        datagen_concurrency: Number of concurrent requests to vLLM for hidden state
            extraction (default: 4).
        preprocessing_kwargs: Raw upstream preprocessing kwargs for DATA_ONLY, OFFLINE,
            and ONLINE modes. The SDK also consumes an optional ``request_timeout`` key
            here for per-request vLLM hidden-state generation.
        training_kwargs: Raw upstream ``TrainerConfig`` kwargs for TRAIN_ONLY, OFFLINE,
            and ONLINE modes. They override matching SDK-generated trainer arguments.
            The SDK consumes ``train_data_ratio`` from this mapping to choose the
            train/validation split.
        target_layer_ids: Specific layer IDs for hidden state extraction. When ``None``,
            auto-selected from the verifier model architecture.
        from_pretrained: Path to a pretrained draft model to resume training from.
        vllm_speculative_config: vLLM speculative-decoding overrides for the managed sidecar.
            This is separate from the speculator's training and data-generation settings.
    """

    num_layers: int = 1
    ttt_steps: int = 3
    norm_before_residual: bool = True
    norm_before_fc: bool = False
    embed_requires_grad: bool = False
    hidden_states_dtype: str = "bfloat16"
    scheduler_type: str = "linear"
    scheduler_warmup_steps: int | None = None
    scheduler_total_steps: int | None = None
    scheduler_num_cosine_cycles: float = 0.5
    checkpoint_freq: float = 1.0
    save_best: bool = False
    log_freq: int = 1
    resume_from_checkpoint: bool = False
    datagen_concurrency: int = 4
    preprocessing_kwargs: SpeculatorsKwargs = field(default_factory=SpeculatorsKwargs, kw_only=True)
    training_kwargs: SpeculatorsKwargs = field(default_factory=SpeculatorsKwargs, kw_only=True)
    target_layer_ids: list[int] | None = None
    from_pretrained: str | None = None
    vllm_speculative_config: VLLMSpeculativeConfig | None = None

    def __post_init__(self) -> None:
        """Validate the nested vLLM configuration."""
        for name in ("preprocessing_kwargs", "training_kwargs"):
            if not isinstance(getattr(self, name), SpeculatorsKwargs):
                raise ValueError(f"{name} must be a SpeculatorsKwargs object.")
        request_timeout = self.preprocessing_kwargs.to_dict().get("request_timeout", 120.0)
        if (
            isinstance(request_timeout, bool)
            or not isinstance(request_timeout, (int, float))
            or not math.isfinite(request_timeout)
            or request_timeout <= 0
        ):
            raise ValueError(
                "preprocessing_kwargs['request_timeout'] must be a positive finite number, "
                f"got {request_timeout!r}."
            )
        train_data_ratio = self.training_kwargs.to_dict().get("train_data_ratio", 0.9)
        if (
            isinstance(train_data_ratio, bool)
            or not isinstance(train_data_ratio, (int, float))
            or not math.isfinite(train_data_ratio)
            or not 0 < train_data_ratio < 1
        ):
            raise ValueError(
                "training_kwargs['train_data_ratio'] must be a number between 0 and 1 "
                f"(exclusive), got {train_data_ratio!r}."
            )
        if self.vllm_speculative_config is not None and not isinstance(
            self.vllm_speculative_config, VLLMSpeculativeConfig
        ):
            raise ValueError(
                "vllm_speculative_config must be a VLLMSpeculativeConfig object or None, "
                f"but got {type(self.vllm_speculative_config).__name__}. Wrap the options, "
                "for example: VLLMSpeculativeConfig(max_model_len=2048)."
            )


@dataclass
class SpeculativeDecodingTrainer:
    """RHAI trainer for custom draft model training via the speculators library.

    Args:
        verifier_model: HuggingFace model ID (e.g. ``"meta-llama/Llama-3.1-8B-Instruct"``)
            or PVC URI (``pvc://<name>/<path>``) pointing to a pre-downloaded model.
        mode: Training mode (TRAIN_ONLY, DATA_ONLY, OFFLINE, or ONLINE).
        speculator_type: Draft model architecture (default: EAGLE3). One of EAGLE3,
            DFLASH, DFLASH2, or DSPARK.
        hidden_states_path: PVC URI (``pvc://<name>/<path>``) to pre-extracted hidden states
            (required for TRAIN_ONLY).
        data_path: PVC URI (``pvc://<name>/<path>``) to preprocessed Arrow dataset
            (required for TRAIN_ONLY).
        dataset_name: Source dataset for DATA_ONLY, OFFLINE, or ONLINE mode. With
            ``regenerate_responses=True``, provide one built-in preset: ``"sharegpt"``,
            ``"ultrachat"``, ``"gsm8k"``, ``"magpie"``, ``"nemotron"``,
            ``"open-perfectblend"``, or ``"hermes-fc"``. With regeneration disabled,
            provide a PVC JSON/JSONL URI in Speculators' supported conversation or
            pre-tokenized format (for example, ``"pvc://shared/data/custom.jsonl"``).
            Hugging Face IDs and direct filesystem paths are not accepted by this SDK field.
        max_samples: Maximum number of dataset samples to use for data generation.
            Useful for quick testing. When ``None`` (default), all samples are used.
        epochs: Training epochs (default: 3).
        lr: Learning rate (default: 1e-4).
        total_seq_len: Maximum sequence length for dataset preprocessing and training
            (default: 8192).
        draft_vocab_size: Vocabulary size for the draft model. Reduced-vocabulary
            mappings require token-frequency statistics or existing mappings. If those
            are unavailable, the full verifier vocabulary is used.
        training_resources: Resources for the training container. Maps to
            ``resources_per_node`` in the CRD. Example:
            ``{"nvidia.com/gpu": 2, "memory": "64Gi", "cpu": "4"}``.
        vllm_resources: Resources for the managed vLLM sidecar container. Required in
            DATA_ONLY and ONLINE modes unless DATA_ONLY uses an external endpoint. The GPU
            count is passed to the sidecar runtime for tensor-parallel configuration.
            Example: ``{"nvidia.com/gpu": 2, "memory": "96Gi", "cpu": "4"}``.
        vllm_gpu_memory_utilization: Fraction of GPU memory for vLLM (default: 0.9).
        vllm_max_model_len: Maximum context length for the managed vLLM sidecar. When
            ``None`` (default), vLLM uses its default maximum model length.
        config: A ``SpeculatorConfig`` containing advanced speculator training and
            data-generation settings. To configure the managed vLLM sidecar, set its
            ``vllm_speculative_config`` field to a ``VLLMSpeculativeConfig`` instance;
            this nested setting is separate from the training/data options.
        packages_to_install: Python packages to install before training.
        pip_index_urls: PyPI index URLs for package installation.
        env: Environment variables to set in training pods.
        output_dir: Directory for saving outputs. Supports PVC URIs
            (pvc://<name>/<path>). The SDK auto-mounts the volume and resolves the path.
        regenerate_responses: When True, regenerate assistant responses with the verifier
            through vLLM before preprocessing. ``dataset_name`` must be one of these
            built-in presets: ``sharegpt``, ``ultrachat``, ``gsm8k``, ``magpie``,
            ``nemotron``, ``open-perfectblend``, or ``hermes-fc``. The generated
            ``regenerated_responses.jsonl`` is saved under ``output_dir`` and then
            preprocessed. For ``hermes-fc``, managed vLLM sidecars enable Hermes
            tool-call parsing automatically. Configure a self-managed vLLM endpoint
            separately. When False (default), provide an existing supported PVC
            JSON/JSONL dataset. Only supported in DATA_ONLY, OFFLINE, and ONLINE modes.
        vllm_endpoint: URL of self-managed vLLM endpoint for hidden state extraction.
            Required for OFFLINE mode. Optional for DATA_ONLY mode (skips sidecar).
            Example: ``"http://vllm-verifier-svc:8000/v1"``. The server must mount
            the same PVC used for ``hidden_states_path``/``output_dir`` at the
            identical absolute path as the Trainer pod: extraction moves files by
            local path, not over HTTP, so a mismatched mount point fails with
            ``FileNotFoundError``.
        vllm_readiness_timeout_minutes: Maximum time in minutes to wait for the vLLM
            server to become ready. The server may take longer for large models that
            require downloading or loading into GPU memory. Increase this value if your
            model is large. Must be at least 1 (default: 60).
        enable_progression_tracking: Enable progression tracking (default: True).
        metrics_port: HTTP server port for metrics endpoint (default: 28080).
        metrics_poll_interval_seconds: How often controller polls metrics (default: 30).
    """

    verifier_model: str
    mode: SpeculatorMode
    training_resources: dict | None = None
    speculator_type: SpeculatorType = SpeculatorType.EAGLE3
    hidden_states_path: str | None = None
    data_path: str | None = None
    dataset_name: str | None = None
    max_samples: int | None = None
    epochs: int = 3
    lr: float = 1e-4
    total_seq_len: int = 2048
    draft_vocab_size: int | None = None
    vllm_resources: dict | None = None
    vllm_gpu_memory_utilization: float = 0.9
    vllm_max_model_len: int | None = field(default=None, kw_only=True)
    config: SpeculatorConfig | None = None
    packages_to_install: list[str] | None = None
    pip_index_urls: list[str] = field(
        default_factory=lambda: list(constants.DEFAULT_PIP_INDEX_URLS)
    )
    env: dict[str, str] | None = None
    output_dir: str | None = None
    regenerate_responses: bool = False
    vllm_endpoint: str | None = None
    vllm_readiness_timeout_minutes: int = 60
    enable_progression_tracking: bool = True
    metrics_port: int = 28080
    metrics_poll_interval_seconds: int = 30

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        supported_modes = {
            SpeculatorMode.TRAIN_ONLY,
            SpeculatorMode.DATA_ONLY,
            SpeculatorMode.OFFLINE,
            SpeculatorMode.ONLINE,
        }
        if self.mode not in supported_modes:
            raise NotImplementedError(
                f"Mode '{self.mode.value}' is not yet supported. "
                f"Currently supported modes: {', '.join(m.value for m in supported_modes)}."
            )

        if self.speculator_type not in _SUPPORTED_SPECULATOR_TYPES:
            raise NotImplementedError(
                f"Speculator type '{self.speculator_type.value}' is not yet supported. "
                f"Currently supported types: "
                f"{', '.join(t.value for t in _SUPPORTED_SPECULATOR_TYPES)}."
            )

        if self.config is not None:
            if self.mode == SpeculatorMode.DATA_ONLY and self.config.training_kwargs.to_dict():
                raise ValueError(
                    "config.training_kwargs is only supported in TRAIN_ONLY, OFFLINE, "
                    "and ONLINE modes."
                )
            if (
                self.mode == SpeculatorMode.TRAIN_ONLY
                and self.config.preprocessing_kwargs.to_dict()
            ):
                raise ValueError(
                    "config.preprocessing_kwargs is only supported in DATA_ONLY, OFFLINE, "
                    "and ONLINE modes."
                )

        _uses_external_vllm = self.vllm_endpoint is not None

        if (
            self.mode in (SpeculatorMode.TRAIN_ONLY, SpeculatorMode.OFFLINE)
            or (self.mode == SpeculatorMode.DATA_ONLY and _uses_external_vllm)
        ) and not self.hidden_states_path:
            raise ValueError(
                f"hidden_states_path is required for {self.mode.name} mode. "
                "Provide a PVC URI (pvc://<name>/<path>)."
            )

        if (
            self.mode in (SpeculatorMode.TRAIN_ONLY, SpeculatorMode.OFFLINE)
            and self.hidden_states_path
            and not self.hidden_states_path.startswith(PVC_URI_SCHEME)
        ):
            raise ValueError(
                f"hidden_states_path must use a PVC URI (pvc://<name>/<path>), "
                f"got {self.hidden_states_path!r}."
            )

        if self.mode == SpeculatorMode.TRAIN_ONLY and not self.data_path:
            raise ValueError(
                "data_path is required for TRAIN_ONLY mode. "
                "Provide a PVC URI (pvc://<name>/<path>) to the preprocessed Arrow dataset."
            )

        if self.data_path and not self.data_path.startswith(PVC_URI_SCHEME):
            raise ValueError(
                f"data_path must use a PVC URI (pvc://<name>/<path>), got {self.data_path!r}."
            )

        if not self.output_dir:
            raise ValueError(
                f"output_dir is required for {self.mode.name} mode. "
                "Provide a PVC URI (pvc://<name>/<path>)."
            )

        if not self.output_dir.startswith(PVC_URI_SCHEME):
            raise ValueError(
                f"output_dir must use a PVC URI (pvc://<name>/<path>), got {self.output_dir!r}. "
                "Shared PVC storage is required for the vLLM sidecar and main container "
                "to exchange hidden states."
            )

        if (
            self.mode in (SpeculatorMode.DATA_ONLY, SpeculatorMode.OFFLINE, SpeculatorMode.ONLINE)
            and not self.dataset_name
        ):
            raise ValueError(
                f"dataset_name is required for {self.mode.name} mode. "
                f"Provide a built-in name from {_REGEN_SUPPORTED_DATASETS} or "
                "a PVC URI to a .json/.jsonl file (e.g. 'pvc://shared/data/custom.jsonl')."
            )

        if (
            self.dataset_name
            and not self.dataset_name.startswith(PVC_URI_SCHEME)
            and self.dataset_name not in _REGEN_SUPPORTED_DATASETS
        ):
            raise ValueError(
                f"dataset_name must be a built-in name {_REGEN_SUPPORTED_DATASETS} or a PVC URI "
                f"to a .json/.jsonl file (e.g. 'pvc://shared/data/custom.jsonl'), "
                f"got {self.dataset_name!r}."
            )
        if (
            self.dataset_name
            and self.dataset_name.startswith(PVC_URI_SCHEME)
            and not (self.dataset_name.endswith(".json") or self.dataset_name.endswith(".jsonl"))
        ):
            raise ValueError(
                f"dataset_name PVC URI must point to a .json or .jsonl file, "
                f"got {self.dataset_name!r}."
            )

        if (
            self.mode in (SpeculatorMode.DATA_ONLY, SpeculatorMode.OFFLINE, SpeculatorMode.ONLINE)
            and self.dataset_name in _REGEN_SUPPORTED_DATASETS
            and not self.regenerate_responses
        ):
            raise ValueError(
                f"Built-in dataset_name '{self.dataset_name}' requires "
                "regenerate_responses=True. With regeneration disabled, provide a "
                f"PVC JSON/JSONL URI in a supported format instead. Supported built-ins: "
                f"{', '.join(_REGEN_SUPPORTED_DATASETS)}."
            )

        if (
            self.mode == SpeculatorMode.OFFLINE
            or (self.mode == SpeculatorMode.DATA_ONLY and _uses_external_vllm)
        ) and not self.verifier_model.startswith(PVC_URI_SCHEME):
            raise ValueError(
                f"verifier_model must be a PVC URI (pvc://<name>/<path>) for "
                f"{self.mode.name} mode with a self-managed vLLM endpoint. "
                "The self-managed vLLM instance already has the model on shared storage, "
                "so the training pod reads it from the same PVC."
            )

        if self.mode == SpeculatorMode.OFFLINE or (
            self.mode == SpeculatorMode.DATA_ONLY and _uses_external_vllm
        ):
            cfg = self.config or SpeculatorConfig()
            if cfg.target_layer_ids is None:
                raise ValueError(
                    f"config.target_layer_ids is required for {self.mode.name} mode "
                    f"with a self-managed vLLM endpoint. Set it to the exact "
                    "layer-id list your vLLM server extracts hidden states for: "
                    "the N auxiliary layers the draft model trains on, plus one "
                    "trailing layer id for the target distribution (typically the "
                    "verifier's final hidden-state layer). If you started that "
                    "vLLM server with the upstream launch_vllm.py CLI, this is the "
                    "same list its --target-layer-ids resolves to, including the "
                    "trailing layer its --include-last-layer flag adds by default. "
                    "Set it via SpeculatorConfig(target_layer_ids=[...]). See "
                    "https://docs.vllm.ai/projects/speculators/en/latest/cli/launch_vllm/"
                )

        if self.mode == SpeculatorMode.OFFLINE and not self.vllm_endpoint:
            raise ValueError(
                "vllm_endpoint is required for OFFLINE mode. "
                "Provide the URL of your self-managed vLLM endpoint "
                "(e.g. 'http://vllm-svc:8000/v1')."
            )

        if self.vllm_endpoint is not None and self.mode not in (
            SpeculatorMode.OFFLINE,
            SpeculatorMode.DATA_ONLY,
        ):
            raise ValueError(
                "vllm_endpoint (self-managed vLLM server) is only supported in "
                "OFFLINE and DATA_ONLY modes."
            )

        if (
            self.mode == SpeculatorMode.DATA_ONLY
            and _uses_external_vllm
            and self.vllm_resources is not None
        ):
            raise ValueError(
                "vllm_resources cannot be used with vllm_endpoint in DATA_ONLY mode. "
                "The self-managed vLLM server's resources are configured externally."
            )

        if self.max_samples is not None:
            if self.mode not in (
                SpeculatorMode.DATA_ONLY,
                SpeculatorMode.OFFLINE,
                SpeculatorMode.ONLINE,
            ):
                raise ValueError(
                    "max_samples is only supported in DATA_ONLY, OFFLINE, and ONLINE modes."
                )
            if not isinstance(self.max_samples, int) or self.max_samples < 1:
                raise ValueError(
                    f"max_samples must be a positive integer, got {self.max_samples!r}."
                )

        if self.regenerate_responses and self.mode not in (
            SpeculatorMode.DATA_ONLY,
            SpeculatorMode.OFFLINE,
            SpeculatorMode.ONLINE,
        ):
            raise ValueError(
                "regenerate_responses is only supported in DATA_ONLY, OFFLINE, and ONLINE modes."
            )

        if self.regenerate_responses and self.dataset_name not in _REGEN_SUPPORTED_DATASETS:
            raise ValueError(
                f"regenerate_responses requires dataset_name to be a built-in preset "
                f"from {_REGEN_SUPPORTED_DATASETS}, got {self.dataset_name!r}."
            )

        if not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError(f"epochs must be a positive integer, got {self.epochs!r}.")

        if not isinstance(self.lr, (int, float)) or self.lr <= 0:
            raise ValueError(f"lr must be a positive number, got {self.lr!r}.")

        if not isinstance(self.total_seq_len, int) or self.total_seq_len < 1:
            raise ValueError(
                f"total_seq_len must be a positive integer, got {self.total_seq_len!r}."
            )

        if self.mode != SpeculatorMode.DATA_ONLY and (
            not isinstance(self.training_resources, dict) or not self.training_resources
        ):
            raise ValueError(
                f"training_resources is required for {self.mode.value} mode. "
                "Example: {'nvidia.com/gpu': 2, 'memory': '64Gi', 'cpu': '4'}"
            )

        _needs_sidecar = self.mode in (SpeculatorMode.DATA_ONLY, SpeculatorMode.ONLINE)
        if self.mode == SpeculatorMode.DATA_ONLY and _uses_external_vllm:
            _needs_sidecar = False
        if _needs_sidecar and not self.vllm_resources:
            raise ValueError(
                f"vllm_resources is required for {self.mode.value} mode. "
                "Example: {'nvidia.com/gpu': 1, 'memory': '96Gi', 'cpu': '4'}"
            )

        if self.training_resources is not None and (
            not isinstance(self.training_resources, dict) or not self.training_resources
        ):
            raise ValueError(
                "training_resources must be a non-empty dict when provided. "
                "Example: {'nvidia.com/gpu': 2, 'memory': '64Gi', 'cpu': '4'}"
            )

        if self.vllm_resources is not None and (
            not isinstance(self.vllm_resources, dict) or not self.vllm_resources
        ):
            raise ValueError(
                "vllm_resources must be a non-empty dict when provided. "
                "Example: {'nvidia.com/gpu': 1, 'memory': '96Gi', 'cpu': '4'}"
            )
        if self.vllm_resources is not None:
            raw_vllm_gpus = self.vllm_resources.get("nvidia.com/gpu", 1)
            if isinstance(raw_vllm_gpus, bool):
                raise ValueError("vllm_resources['nvidia.com/gpu'] must be a positive integer.")
            try:
                vllm_gpus = int(raw_vllm_gpus)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    "vllm_resources['nvidia.com/gpu'] must be a positive integer."
                ) from error
            if vllm_gpus < 1 or str(vllm_gpus) != str(raw_vllm_gpus).strip():
                raise ValueError("vllm_resources['nvidia.com/gpu'] must be a positive integer.")

        if (
            isinstance(self.vllm_gpu_memory_utilization, bool)
            or not isinstance(self.vllm_gpu_memory_utilization, (int, float))
            or self.vllm_gpu_memory_utilization <= 0
            or self.vllm_gpu_memory_utilization > 1.0
        ):
            raise ValueError(
                "vllm_gpu_memory_utilization must be in range (0, 1.0], "
                f"got {self.vllm_gpu_memory_utilization!r}."
            )

        if self.vllm_max_model_len is not None and (
            isinstance(self.vllm_max_model_len, bool)
            or not isinstance(self.vllm_max_model_len, int)
            or self.vllm_max_model_len < 1
        ):
            raise ValueError(
                "vllm_max_model_len must be a positive integer or None, "
                f"got {self.vllm_max_model_len!r}."
            )

        if isinstance(self.vllm_readiness_timeout_minutes, bool) or not isinstance(
            self.vllm_readiness_timeout_minutes, int
        ):
            raise ValueError(
                "vllm_readiness_timeout_minutes must be an integer, "
                f"got {type(self.vllm_readiness_timeout_minutes).__name__}"
            )
        if self.vllm_readiness_timeout_minutes < 1:
            raise ValueError(
                "vllm_readiness_timeout_minutes must be at least 1, "
                f"got {self.vllm_readiness_timeout_minutes}"
            )

        _valid_schedulers = ("linear", "cosine", "none")
        if self.config is not None and self.config.scheduler_type not in _valid_schedulers:
            raise ValueError(
                f"config.scheduler_type must be one of {_valid_schedulers}, "
                f"got '{self.config.scheduler_type}'."
            )

        if self.config is not None and self.config.hidden_states_dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"config.hidden_states_dtype must be one of {_SUPPORTED_DTYPES}, "
                f"got '{self.config.hidden_states_dtype}'."
            )

        if self.config is not None and self.config.from_pretrained is not None:
            raise NotImplementedError(
                "config.from_pretrained is not yet supported. "
                "The Speculators draft model classes' from_training_args() does not "
                "implement checkpoint resumption from a pretrained draft model."
            )

        if not isinstance(self.metrics_port, int):
            raise ValueError(
                f"metrics_port must be an integer, got {type(self.metrics_port).__name__}"
            )
        if self.metrics_port < 1024 or self.metrics_port > 65535:
            raise ValueError(f"metrics_port must be in range 1024-65535, got {self.metrics_port}")

        if not isinstance(self.metrics_poll_interval_seconds, int):
            raise ValueError(
                f"metrics_poll_interval_seconds must be an integer, "
                f"got {type(self.metrics_poll_interval_seconds).__name__}"
            )
        if self.metrics_poll_interval_seconds < 5 or self.metrics_poll_interval_seconds > 300:
            raise ValueError(
                f"metrics_poll_interval_seconds must be in range 5-300 seconds, "
                f"got {self.metrics_poll_interval_seconds}"
            )

        if self.output_dir:
            from kubeflow.trainer.rhai.utils import normalize_and_validate_output_dir

            self.output_dir = normalize_and_validate_output_dir(self.output_dir)

        if (
            self.output_dir
            and "://" in self.output_dir
            and not self.output_dir.startswith(PVC_URI_SCHEME)
        ):
            raise NotImplementedError(
                f"output_dir scheme '{self.output_dir.split('://')[0]}://' is not yet supported "
                f"for SpeculativeDecodingTrainer. Currently only PVC URIs (pvc://<name>/<path>) "
                f"or direct paths are supported."
            )

        if self.hidden_states_path:
            from kubeflow.trainer.rhai.utils import normalize_and_validate_output_dir

            self.hidden_states_path = normalize_and_validate_output_dir(self.hidden_states_path)

        if (
            self.hidden_states_path
            and "://" in self.hidden_states_path
            and not self.hidden_states_path.startswith(PVC_URI_SCHEME)
        ):
            raise NotImplementedError(
                f"hidden_states_path scheme "
                f"'{self.hidden_states_path.split('://')[0]}://' is not yet supported "
                f"for SpeculativeDecodingTrainer. Currently only PVC URIs (pvc://<name>/<path>) "
                f"or direct paths are supported."
            )

        if self.dataset_name and self.dataset_name.startswith(PVC_URI_SCHEME):
            from kubeflow.trainer.rhai.utils import normalize_and_validate_output_dir

            self.dataset_name = normalize_and_validate_output_dir(self.dataset_name)

        if (
            self.dataset_name
            and "://" in self.dataset_name
            and not self.dataset_name.startswith(PVC_URI_SCHEME)
        ):
            raise NotImplementedError(
                f"dataset_name scheme "
                f"'{self.dataset_name.split('://')[0]}://' is not yet supported "
                f"for SpeculativeDecodingTrainer. Currently only PVC URIs "
                f"(pvc://<name>/<path>.json or .jsonl) or built-in dataset names "
                f"('magpie', 'ultrachat', 'gsm8k') are supported."
            )

        if self.mode in (
            SpeculatorMode.DATA_ONLY,
            SpeculatorMode.TRAIN_ONLY,
            SpeculatorMode.ONLINE,
        ):
            cfg = self.config or SpeculatorConfig()
            if self.verifier_model.startswith(PVC_URI_SCHEME):
                if cfg.target_layer_ids is None:
                    raise ValueError(
                        "config.target_layer_ids is required when verifier_model is a "
                        "PVC URI. The SDK cannot read the model config from the PVC to "
                        "auto-detect layers, so set it explicitly: the N auxiliary "
                        "hidden-state layers the draft model trains on, plus one "
                        "trailing layer id for the target distribution (typically "
                        "the verifier's final hidden-state layer). This exact list "
                        "is what the SDK sends to the managed vLLM sidecar for "
                        "extraction (DATA_ONLY/ONLINE mode), or must match the "
                        "layers already present in your pre-generated hidden-state "
                        "data (TRAIN_ONLY mode). Set it via "
                        "SpeculatorConfig(target_layer_ids=[...]). See "
                        "https://docs.vllm.ai/projects/speculators/en/latest/cli/launch_vllm/"
                    )
            else:
                if cfg.target_layer_ids is None:
                    try:
                        import os

                        from transformers import AutoConfig

                        token = (self.env or {}).get("HF_TOKEN") or os.environ.get("HF_TOKEN")
                        model_config = AutoConfig.from_pretrained(
                            self.verifier_model,
                            trust_remote_code=False,
                            token=token,
                        )
                    except Exception as e:
                        if "gated repo" in str(e).lower():
                            raise ValueError(
                                f"verifier_model {self.verifier_model!r} is a gated "
                                f"HuggingFace model. Set HF_TOKEN in your environment "
                                f"or pass env={{'HF_TOKEN': '<your-token>'}} to "
                                f"authenticate."
                            ) from e
                        raise ValueError(
                            f"verifier_model {self.verifier_model!r} is not a valid "
                            f"HuggingFace model ID. verifier_model "
                            f"must be either a HuggingFace model ID "
                            f"(e.g. 'meta-llama/Llama-3.1-8B-Instruct') or a PVC URI "
                            f"(pvc://<name>/<path>)."
                        ) from e
                    if hasattr(model_config, "text_config"):
                        model_config = model_config.text_config
                    n = model_config.num_hidden_layers
                    cfg.target_layer_ids = [2, n // 2, n - 3, n]
                    self.config = cfg

        cfg = self.config or SpeculatorConfig()
        if cfg.target_layer_ids is not None and len(cfg.target_layer_ids) < 2:
            raise ValueError(
                f"config.target_layer_ids must have at least 2 layers, "
                f"got {len(cfg.target_layer_ids)}: {cfg.target_layer_ids}. "
                "It must list the N auxiliary hidden-state layers the draft "
                "model trains on, plus one trailing layer id for the target "
                "distribution (typically the verifier's final hidden-state "
                "layer), regardless of speculator_type. See "
                "https://docs.vllm.ai/projects/speculators/en/latest/cli/launch_vllm/"
            )


def _wait_for_vllm(health_url: str, timeout_minutes: int = 60) -> None:
    """Wait for vLLM endpoint to become ready. Shared helper injected via inspect.getsource().

    This function is NOT called directly in the SDK. It is extracted as source
    code and injected into the script that runs inside the container.
    """
    import time
    import urllib.error
    import urllib.request

    timeout_secs = timeout_minutes * 60
    start = time.time()
    print(
        f"[Kubeflow] Waiting for vLLM server at {health_url} (timeout={timeout_minutes}m)",
        flush=True,
    )
    while time.time() - start < timeout_secs:
        try:
            urllib.request.urlopen(health_url, timeout=5)
            print("[Kubeflow] vLLM server is ready", flush=True)
            break
        except (urllib.error.URLError, OSError):
            time.sleep(30)
    else:
        raise RuntimeError(
            f"[Kubeflow] vLLM server at {health_url} did not become ready within "
            f"{timeout_minutes} minutes. Common causes: the model is large and takes "
            f"longer to download or load into GPU memory, the vLLM server failed to "
            f"start, or there is a configuration error. Check the vLLM container logs "
            f"for details. To increase the timeout, set vllm_readiness_timeout_minutes "
            f"in SpeculativeDecodingTrainer (current: {timeout_minutes}m)."
        )


def _preprocess_dataset(
    verifier_model: str,
    dataset_name: str,
    data_dir: str,
    total_seq_len: int,
    max_samples: int | None = None,
    render_endpoint: str | None = None,
    preprocessing_kwargs: dict | None = None,
) -> int:
    """Preprocess dataset and save to disk. Shared helper injected via inspect.getsource().

    This function is NOT called directly in the SDK. It is extracted as source
    code and injected into the script that runs inside the container.

    Returns:
        Number of samples in the preprocessed dataset.
    """
    import os

    from speculators.data_generation.preprocessing import load_and_preprocess_dataset

    os.makedirs(data_dir, exist_ok=True)

    print(
        f"[Kubeflow] Preprocessing dataset '{dataset_name}' (seq_len={total_seq_len})", flush=True
    )

    preprocess_kwargs = dict(preprocessing_kwargs or {})
    preprocess_kwargs.update(
        {
            "target_model_path": verifier_model,
            "train_data_paths": [dataset_name],
            "seq_length": total_seq_len,
        }
    )
    if max_samples is not None:
        preprocess_kwargs["max_samples"] = max_samples
    if render_endpoint is not None:
        preprocess_kwargs["render_endpoint"] = render_endpoint
    skip_token_freq = preprocess_kwargs.get("skip_token_freq", True)
    if not isinstance(skip_token_freq, bool):
        raise ValueError("preprocessing_kwargs['skip_token_freq'] must be a bool.")
    if skip_token_freq:
        preprocess_kwargs.pop("token_freq_path", None)
    else:
        preprocess_kwargs["token_freq_path"] = os.path.join(data_dir, "token_freq.pt")
    dataset, processor = load_and_preprocess_dataset(**preprocess_kwargs)
    dataset.save_to_disk(data_dir)
    print(
        f"[Kubeflow] Saved preprocessed dataset to {data_dir} ({len(dataset)} samples)", flush=True
    )
    return len(dataset)


def _setup_eagle3_model(
    speculator_type: str,
    verifier_model: str,
    data_path: str,
    draft_vocab_size: int | None = None,
    num_layers: int = 1,
    ttt_steps: int = 3,
    norm_before_residual: bool = True,
    norm_before_fc: bool = False,
    embed_requires_grad: bool = False,
    target_layer_ids: list[int] | None = None,
    is_distributed: bool = False,
    rank: int = 0,
    model_kwargs: dict | None = None,
):
    """Build a speculator draft model with vocab mappings.

    This shared helper is injected via inspect.getsource().

    Supports Eagle3, DFlash, DFlash2, and DSpark via each architecture's
    ``from_training_args``. ``model_kwargs`` forwards any extra keys from
    ``config.training_kwargs`` that aren't consumed by the named arguments above.

    This function is NOT called directly in the SDK. It is extracted as source
    code and injected into the script that runs inside the container.

    Returns:
        Tuple of (model, verifier_config).
    """
    import importlib
    import os
    from pathlib import Path

    import numpy as np
    from speculators.train.vocab_mapping import build_vocab_mappings_from_distribution
    import torch
    from transformers import AutoConfig

    draft_model_classes = {
        "eagle3": ("speculators.models.eagle3.core", "Eagle3DraftModel"),
        "dflash": ("speculators.models.dflash.core", "DFlashDraftModel"),
        "dflash2": ("speculators.models.dflash2.core", "DFlash2DraftModel"),
        "dspark": ("speculators.models.dspark.core", "DSparkDraftModel"),
    }
    if speculator_type not in draft_model_classes:
        raise ValueError(
            f"Unsupported speculator_type '{speculator_type}'. "
            f"Supported: {sorted(draft_model_classes)}."
        )
    module_name, class_name = draft_model_classes[speculator_type]
    draft_model_cls = getattr(importlib.import_module(module_name), class_name)

    verifier_config = AutoConfig.from_pretrained(verifier_model, token=os.environ.get("HF_TOKEN"))
    if hasattr(verifier_config, "text_config"):
        verifier_config = verifier_config.text_config
    target_vocab_size = verifier_config.vocab_size
    # from_training_args() builds decoder layers from verifier_config.num_hidden_layers,
    # not the num_layers kwarg, so this must be set explicitly.
    verifier_config.num_hidden_layers = num_layers
    # layer_types is read directly from verifier_config, not regenerated, so trim it too.
    if hasattr(verifier_config, "layer_types") and isinstance(verifier_config.layer_types, list):
        verifier_config.layer_types = verifier_config.layer_types[:num_layers]

    d2t_path = Path(data_path) / "d2t.npy"
    t2d_path = Path(data_path) / "t2d.npy"
    token_freq_path = Path(data_path) / "token_freq.pt"

    if not (d2t_path.exists() and t2d_path.exists()) and rank == 0:
        if token_freq_path.exists():
            resolved_draft_vocab = draft_vocab_size or min(8192, target_vocab_size)
            token_freq_dict = torch.load(str(token_freq_path), weights_only=True)
            d2t, t2d = build_vocab_mappings_from_distribution(
                token_freq_dict=token_freq_dict,
                draft_vocab_size=resolved_draft_vocab,
                target_vocab_size=target_vocab_size,
            )
            np.save(str(d2t_path), d2t.cpu().numpy())
            np.save(str(t2d_path), t2d.cpu().numpy())
        else:
            print(
                f"[Kubeflow] Vocabulary frequencies not found at '{token_freq_path}'. "
                f"Using full verifier vocabulary ({target_vocab_size} tokens).",
                flush=True,
            )
    if is_distributed:
        torch.distributed.barrier()

    if d2t_path.exists() and t2d_path.exists():
        d2t = torch.from_numpy(np.load(str(d2t_path)))
        t2d = torch.from_numpy(np.load(str(t2d_path)))
        resolved_draft_vocab = len(d2t)
    else:
        d2t = None
        t2d = None
        resolved_draft_vocab = target_vocab_size

    from_training_kwargs = {
        "draft_vocab_size": resolved_draft_vocab,
        "num_layers": num_layers,
        "norm_before_residual": norm_before_residual,
        "norm_before_fc": norm_before_fc,
        "embed_requires_grad": embed_requires_grad,
        "ttt_steps": ttt_steps,
        "verifier_name_or_path": verifier_model,
        "d2t": d2t,
        "t2d": t2d,
    }
    if target_layer_ids is not None:
        # The verifier target layer isn't part of the draft model's input; its
        # final ID is reserved for the distillation target used by CollateFn.
        from_training_kwargs["target_layer_ids"] = target_layer_ids[:-1]
    if speculator_type in ("dflash", "dflash2", "dspark"):
        # The DFlash family masks anchor tokens in forward() and raises if
        # mask_token_id is unset; Eagle3 doesn't use masking.
        from speculators.train.utils import resolve_mask_token_id

        from_training_kwargs["mask_token_id"] = resolve_mask_token_id(
            verifier_model,
            target_vocab_size,
            (model_kwargs or {}).get("mask_token_id"),
            trust_remote_code=False,
        )
    # model_kwargs (from config.training_kwargs) is applied last so users can
    # override any of the defaults above or add architecture-specific extras.
    from_training_kwargs.update(model_kwargs or {})
    model = draft_model_cls.from_training_args(verifier_config, **from_training_kwargs)

    return model, verifier_config


def _update_draft_config_for_inference(
    save_path: str,
    target_hidden_size: int,
    speculator_type: str,
    target_layer_ids: list[int],
    rank: int = 0,
) -> None:
    """Make saved draft configs inference-compatible (rank 0 only).

    Training uses len(target_layer_ids) target layers (N auxiliary input layers
    plus 1 trailing layer for the target distribution), but inference expects
    only the N auxiliary layers. For every draft config.json under save_path,
    trim the extraction-only trailing layer and set target_hidden_size. Configs
    already trimmed to N layers are skipped, making the update idempotent.

    The speculators Trainer saves checkpoints into subdirectories (0, 1, 2,
    checkpoint_best), so this function searches save_path recursively.

    Only rank 0 performs the modification to avoid race conditions.

    This function is NOT called directly in the SDK. It is extracted as source
    code and injected into the training script that runs inside the container.

    Args:
        save_path: Root directory containing saved checkpoints.
        target_hidden_size: Hidden size of verifier model's target layers.
        speculator_type: Draft model architecture ("eagle3", "dflash", "dflash2", or
            "dspark"). Eagle3 saves its aux hidden-state layer ids under a different
            config key than the DFlash family.
        target_layer_ids: The full layer-id list passed to training (N auxiliary
            layers plus the trailing extraction-only layer). Its length is used to
            detect an untrimmed config.json; only the first len(target_layer_ids) - 1
            entries are kept.
        rank: Distributed training rank (default: 0).
    """
    import json
    import os
    from pathlib import Path

    if rank != 0:
        return

    aux_layer_config_keys = {
        "eagle3": "eagle_aux_hidden_state_layer_ids",
        "dflash": "aux_hidden_state_layer_ids",
        "dflash2": "aux_hidden_state_layer_ids",
        "dspark": "aux_hidden_state_layer_ids",
    }
    layer_key = aux_layer_config_keys.get(speculator_type, "aux_hidden_state_layer_ids")
    untrimmed_len = len(target_layer_ids)
    patched = 0
    for config_path in Path(save_path).rglob("config.json"):
        with open(config_path) as f:
            config = json.load(f)

        layers = config.get(layer_key)
        if not (isinstance(layers, list) and len(layers) == untrimmed_len):
            continue

        config[layer_key] = layers[:-1]
        config["target_hidden_size"] = target_hidden_size
        tmp_path = config_path.with_suffix(".json.tmp")
        with open(tmp_path, "w") as f:
            json.dump(config, f, indent=2)
        os.replace(tmp_path, config_path)
        patched += 1
        print(
            f"[Kubeflow] Updated {config_path}: {layer_key} {layers} -> "
            f"{layers[:-1]}, target_hidden_size={target_hidden_size}",
            flush=True,
        )

    print(
        f"[Kubeflow] Updated {patched} {speculator_type} draft config.json file(s) "
        f"(target_hidden_size={target_hidden_size})",
        flush=True,
    )


def _regenerate_responses(
    dataset_name: str,
    save_path: str,
    vllm_endpoint: str,
    max_samples: int | None = None,
) -> str:
    """Regenerate dataset responses using the verifier model via vLLM.

    Sends prompts to the vLLM chat completions endpoint to produce on-policy
    responses, improving draft model alignment with the target model.

    This function is NOT called directly in the SDK. It is extracted as source
    code and injected into the training script that runs inside the container.

    Args:
        dataset_name: Original dataset name (maps to regeneration dataset).
        save_path: Directory to write regenerated JSONL output.
        vllm_endpoint: vLLM endpoint URL (e.g. ``http://localhost:8234/v1``).
        max_samples: Maximum number of samples to regenerate.

    Returns:
        Path to the regenerated JSONL file.
    """
    import os
    from pathlib import Path
    import subprocess
    import sys

    if "_set_phase" in globals():
        _set_phase("regenerating_responses", 5)  # noqa: F821

    print(f"[Kubeflow] Regenerating responses via vLLM endpoint '{vllm_endpoint}'", flush=True)
    print(
        "[Kubeflow] Built-in response-regeneration datasets: "
        "sharegpt, ultrachat, gsm8k, magpie, nemotron, open-perfectblend, hermes-fc",
        flush=True,
    )

    os.makedirs(save_path, exist_ok=True)
    regen_output = str(Path(save_path) / "regenerated_responses.jsonl")
    chat_endpoint = vllm_endpoint.rstrip("/").rsplit("/v1", 1)[0] + "/v1/chat/completions"

    regen_cmd = [
        sys.executable,
        "-m",
        "speculators",
        "regenerate-responses",
        "--endpoint",
        chat_endpoint,
        "--dataset",
        dataset_name,
        "--outfile",
        regen_output,
    ]
    if max_samples is not None:
        regen_cmd.extend(["--limit", str(max_samples)])
    print(f"[Kubeflow] Regenerating responses using dataset '{dataset_name}'", flush=True)
    regen_result = subprocess.run(regen_cmd, capture_output=False)
    if regen_result.returncode != 0:
        raise RuntimeError(
            f"Speculators regenerate-responses exited with code {regen_result.returncode}"
        )
    print(f"[Kubeflow] Responses saved to {regen_output}", flush=True)
    return regen_output


def _speculator_data_only(
    verifier_model: str,
    dataset_name: str,
    save_path: str,
    total_seq_len: int,
    max_samples: int | None = None,
    preprocessing_kwargs: dict | None = None,
    vllm_endpoint: str = "http://localhost:8234/v1",
    concurrency: int = 4,
    regenerate_responses: bool = False,
    hidden_states_path: str | None = None,
    vllm_readiness_timeout_minutes: int = 60,
) -> None:
    """Data extraction function injected into pods via inspect.getsource().

    Extracts hidden states from the verifier model via a vLLM endpoint.
    The vLLM server is provided either by the Kubernetes sidecar container
    (DATA_ONLY mode).

    This function is NOT called directly in the SDK. It is extracted as source
    code and injected into the script that runs inside the container.
    """
    import os
    import subprocess
    import sys

    preprocessing_options = dict(preprocessing_kwargs or {})
    request_timeout = preprocessing_options.pop("request_timeout", 120.0)

    hidden_states_dir = hidden_states_path or os.path.join(save_path, "hidden_states")
    os.makedirs(save_path, exist_ok=True)
    os.makedirs(hidden_states_dir, exist_ok=True)

    rank = int(os.environ.get("RANK", "0"))
    marker_name = f"{EXTRACTION_INCOMPLETE_MARKER}.rank-{rank}"  # noqa: F821
    incomplete_marker = os.path.join(hidden_states_dir, marker_name)

    if os.path.exists(incomplete_marker):
        print(
            f"[Kubeflow] Warning: Previous data extraction for rank {rank} did not complete. "
            "Restarting extraction from the beginning.",
            flush=True,
        )
    elif any(f.endswith(".safetensors") for f in os.listdir(hidden_states_dir)):
        print("[Kubeflow] Data extraction already completed. Skipping.", flush=True)
        if "_mark_data_complete" in globals():
            _mark_data_complete()  # noqa: F821
        if "_set_phase" in globals():
            _set_phase("complete", 100)  # noqa: F821
        return

    try:
        with open(incomplete_marker, "w") as f:
            f.write(f"Data extraction in progress (rank {rank})")
    except Exception as e:
        print(
            f"[Kubeflow] Warning: Failed to write sentinel file: {e}. "
            "Check local disk space and write permissions in output_dir.",
            flush=True,
        )

    if "_set_phase" in globals():
        _set_phase("checking_vllm", 5)  # noqa: F821

    endpoint = vllm_endpoint.rstrip("/")
    if not endpoint.endswith("/v1"):
        endpoint += "/v1"
    print(f"[Kubeflow] Using vLLM endpoint: {endpoint}", flush=True)
    vllm_base = endpoint.rsplit("/v1", 1)[0]
    health = vllm_base + "/health"
    _wait_for_vllm(health, timeout_minutes=vllm_readiness_timeout_minutes)

    if regenerate_responses:
        if rank == 0:
            dataset_name = _regenerate_responses(dataset_name, save_path, endpoint, max_samples)
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            import torch
            import torch.distributed as dist

            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
            if not dist.is_initialized():
                dist.init_process_group(backend="nccl")
            dist.barrier()
        if rank != 0:
            regen_output = os.path.join(save_path, "regenerated_responses.jsonl")
            if os.path.exists(regen_output):
                dataset_name = regen_output

    if "_set_phase" in globals():
        _set_phase("preprocessing", 10)  # noqa: F821

    num_samples = _preprocess_dataset(
        verifier_model,
        dataset_name,
        save_path,
        total_seq_len,
        max_samples,
        render_endpoint=vllm_base,
        preprocessing_kwargs=preprocessing_options,
    )

    if "_start_data_progress_server" in globals():
        _start_data_progress_server(hidden_states_dir, num_samples)  # noqa: F821

    if "_set_phase" in globals():
        _set_phase("extracting", 15)  # noqa: F821

    print(
        f"[Kubeflow] Extracting hidden states from '{verifier_model}' to '{hidden_states_dir}'",
        flush=True,
    )

    script_path = "/tmp/generate_offline_data.py"
    if not os.path.exists(script_path):
        import base64

        script_content = base64.b64decode(_DATAGEN_SCRIPT_B64).decode("utf-8")  # noqa: F821
        with open(script_path, "w") as f:
            f.write(script_content)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    datagen_cmd = [
        sys.executable,
        script_path,
        "--preprocessed-data",
        save_path,
        "--endpoint",
        endpoint,
        "--output",
        hidden_states_dir,
        "--concurrency",
        str(concurrency),
        "--world-size",
        str(world_size),
        "--rank",
        str(rank),
        "--request-timeout",
        str(request_timeout),
    ]
    if hidden_states_path:
        datagen_cmd.extend(["--hidden-states-dir", hidden_states_path])
    else:
        datagen_cmd.extend(["--model", verifier_model])
    if max_samples is not None:
        datagen_cmd.extend(["--max-samples", str(max_samples)])
    print(
        f"[Kubeflow] Running hidden state extraction (concurrency={concurrency}, rank={rank}/{world_size})",
        flush=True,
    )
    result = subprocess.run(datagen_cmd, capture_output=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Speculators generate-offline-data exited with code {result.returncode}"
        )

    if os.path.exists(incomplete_marker):
        try:
            os.remove(incomplete_marker)
        except Exception as e:
            print(
                f"[Kubeflow] Warning: Failed to remove sentinel file: {e}. "
                f"A stale marker may cause re-extraction on next run. "
                f"Remove it manually from: {incomplete_marker}",
                flush=True,
            )
    if "_set_phase" in globals():
        _set_phase("complete", 100)  # noqa: F821

    print(
        f"[Kubeflow] Data extraction complete. Hidden states saved to '{hidden_states_dir}'",
        flush=True,
    )


def _speculator_train_only(
    verifier_model: str,
    data_path: str,
    hidden_states_path: str,
    save_path: str,
    epochs: int,
    lr: float,
    total_seq_len: int,
    speculator_type: str,
    draft_vocab_size: int | None = None,
    hidden_states_dtype: str = "bfloat16",
    num_layers: int = 1,
    ttt_steps: int = 3,
    norm_before_residual: bool = True,
    norm_before_fc: bool = False,
    embed_requires_grad: bool = False,
    scheduler_type: str = "linear",
    scheduler_warmup_steps: int | None = None,
    scheduler_total_steps: int | None = None,
    scheduler_num_cosine_cycles: float = 0.5,
    checkpoint_freq: float = 1.0,
    save_best: bool = False,
    log_freq: int = 1,
    resume_from_checkpoint: bool = False,
    from_pretrained: str | None = None,
    target_layer_ids: list[int] | None = None,
    training_kwargs: dict | None = None,
) -> None:
    """Training function injected into pods via inspect.getsource().

    This function is NOT called directly in the SDK. It is extracted as source
    code and injected into the training script that runs inside the container.
    """
    import contextlib
    import os
    from pathlib import Path

    from hs_connectors import FileTransfer
    from speculators.train.data import ArrowDataset, CollateFn
    from speculators.train.distributed import (
        get_rank,
        get_world_size,
        is_distributed as speculators_is_distributed,
        maybe_setup_distributed,
    )
    from speculators.train.distributed_batch_sampler import (
        MultipackDistributedBatchSamplerV2,
    )
    from speculators.train.trainer import Trainer, TrainerConfig
    import torch
    from torch.utils.data import DataLoader

    if target_layer_ids is None:
        raise ValueError("target_layer_ids is required for draft model training.")

    # TrainerConfig rejects unknown kwargs, so only its own fields are filtered out for it.
    extra_kwargs = dict(training_kwargs or {})
    train_data_ratio = extra_kwargs.pop("train_data_ratio", 0.9)
    trainer_overrides = {k: v for k, v in extra_kwargs.items() if k in TrainerConfig._fields}

    if "_set_phase" in globals():
        _set_phase("initializing", 0)  # noqa: F821

    rank = int(os.environ.get("RANK", "0"))
    marker_name = f"{EXTRACTION_INCOMPLETE_MARKER}.rank-{rank}"  # noqa: F821
    own_marker = os.path.join(hidden_states_path, marker_name)
    if os.path.exists(own_marker):
        raise RuntimeError(
            f"Incomplete data extraction detected at '{hidden_states_path}' "
            f"for rank {rank}. "
            "Re-run data extraction (DATA_ONLY mode) before training."
        )

    maybe_setup_distributed()
    rank = get_rank()
    is_distributed = speculators_is_distributed()

    model, verifier_config = _setup_eagle3_model(
        speculator_type=speculator_type,
        verifier_model=verifier_model,
        data_path=data_path,
        draft_vocab_size=draft_vocab_size,
        num_layers=num_layers,
        ttt_steps=ttt_steps,
        norm_before_residual=norm_before_residual,
        norm_before_fc=norm_before_fc,
        embed_requires_grad=embed_requires_grad,
        target_layer_ids=target_layer_ids,
        is_distributed=is_distributed,
        rank=rank,
        model_kwargs=extra_kwargs,
    )

    max_len = total_seq_len
    hs_dtype = getattr(torch, hidden_states_dtype)
    # Eagle3 shifts hidden states by one position before collation; the DFlash
    # family (DFlash, DFlash2, DSpark) consumes them unshifted.
    preprocess_fn = None
    if speculator_type == "eagle3":
        from speculators.models.eagle3.data import shift_batch

        preprocess_fn = shift_batch
    collate_fn = CollateFn(
        max_len,
        verifier_config.hidden_size,
        num_target_layers=len(target_layer_ids) - 1,
        dtype=hs_dtype,
        preprocess=preprocess_fn,
    )

    hs_transfer = FileTransfer(Path(hidden_states_path))
    train_dataset = ArrowDataset(
        max_len=max_len,
        datapath=data_path,
        transfer=hs_transfer,
        train_ratio=train_data_ratio,
        split="train",
        on_missing="skip",
        hidden_states_dtype=hs_dtype,
    )
    val_dataset = ArrowDataset(
        max_len=max_len,
        datapath=data_path,
        transfer=hs_transfer,
        train_ratio=train_data_ratio,
        split="val",
        on_missing="skip",
        hidden_states_dtype=hs_dtype,
    )

    world_size = get_world_size()
    rank = get_rank()

    train_batch_sampler = MultipackDistributedBatchSamplerV2(
        batch_max_length=max_len,
        lengths=train_dataset.approx_lengths,
        num_replicas=world_size,
        rank=rank,
    )
    val_batch_sampler = MultipackDistributedBatchSamplerV2(
        batch_max_length=max_len,
        lengths=val_dataset.approx_lengths,
        num_replicas=world_size,
        rank=rank,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_batch_sampler,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(val_dataset, batch_sampler=val_batch_sampler, collate_fn=collate_fn)

    with contextlib.suppress(NameError):
        _set_steps_per_epoch(len(train_loader))  # noqa: F821

    model_trainer_kwargs = {
        "ttt_steps": ttt_steps,
        "ttt_step_loss_decay": 1.0,
        "loss_fn": "kl_div",
        "loss_implementation": "fused",
    }
    model_trainer_kwargs.update(extra_kwargs)
    train_call_kwargs, val_call_kwargs = type(model).get_trainer_kwargs(**model_trainer_kwargs)

    trainer_config_kwargs = {
        "lr": lr,
        "num_epochs": epochs,
        "save_path": save_path,
        "resume_from_checkpoint": resume_from_checkpoint,
        "train_call_kwargs": train_call_kwargs,
        "val_call_kwargs": val_call_kwargs,
        "scheduler_type": scheduler_type,
        "scheduler_warmup_steps": scheduler_warmup_steps,
        "scheduler_total_steps": scheduler_total_steps,
        "scheduler_num_cosine_cycles": scheduler_num_cosine_cycles,
        "checkpoint_freq": checkpoint_freq,
        "save_best": save_best,
        "hidden_states_dtype": hs_dtype,
        "log_freq": log_freq,
    }
    trainer_config_kwargs.update(trainer_overrides)
    config = TrainerConfig(**trainer_config_kwargs)
    if resume_from_checkpoint and rank == 0:
        interrupted_path = Path(save_path) / "interrupted"
        if interrupted_path.exists():
            import shutil

            shutil.rmtree(str(interrupted_path))
            print(
                f"[Kubeflow] Removed interrupted checkpoint at {interrupted_path}",
                flush=True,
            )
    if resume_from_checkpoint and is_distributed:
        torch.distributed.barrier()

    if "_set_phase" in globals():
        _set_phase("training", 15)  # noqa: F821

    trainer = Trainer(model, config, train_loader, val_loader)
    trainer.run_training()

    # Set config.json for inference (remove trailing layer, set target_hidden_size)
    _update_draft_config_for_inference(
        save_path=save_path,
        target_hidden_size=verifier_config.hidden_size,
        speculator_type=speculator_type,
        target_layer_ids=target_layer_ids,
        rank=rank,
    )

    if "_set_phase" in globals():
        _set_phase("complete", 100)  # noqa: F821


def _speculator_online(
    verifier_model: str,
    dataset_name: str,
    output_dir: str,
    epochs: int,
    lr: float,
    total_seq_len: int,
    speculator_type: str,
    draft_vocab_size: int | None = None,
    max_samples: int | None = None,
    preprocessing_kwargs: dict | None = None,
    hidden_states_dtype: str = "bfloat16",
    num_layers: int = 1,
    ttt_steps: int = 3,
    norm_before_residual: bool = True,
    norm_before_fc: bool = False,
    embed_requires_grad: bool = False,
    scheduler_type: str = "linear",
    scheduler_warmup_steps: int | None = None,
    scheduler_total_steps: int | None = None,
    scheduler_num_cosine_cycles: float = 0.5,
    checkpoint_freq: float = 1.0,
    save_best: bool = False,
    log_freq: int = 1,
    resume_from_checkpoint: bool = False,
    regenerate_responses: bool = False,
    from_pretrained: str | None = None,
    target_layer_ids: list[int] | None = None,
    training_kwargs: dict | None = None,
    vllm_endpoint: str = "http://localhost:8234/v1",
    vllm_readiness_timeout_minutes: int = 60,
) -> None:
    """Online training function injected into pods via inspect.getsource().

    Combines preprocessing, vLLM sidecar wait, model setup, and training
    in a single function. Hidden states are generated on-the-fly from the
    vLLM sidecar and deleted after use (not saved to disk).

    This function is NOT called directly in the SDK. It is extracted as source
    code and injected into the training script that runs inside the container.
    """
    import contextlib
    import os

    preprocessing_options = dict(preprocessing_kwargs or {})
    request_timeout = preprocessing_options.pop("request_timeout", 120.0)

    if target_layer_ids is None:
        raise ValueError("target_layer_ids is required for draft model training.")

    # TrainerConfig rejects unknown kwargs, so only its own fields are filtered out for it.
    extra_kwargs = dict(training_kwargs or {})
    train_data_ratio = extra_kwargs.pop("train_data_ratio", 0.9)

    if "_set_phase" in globals():
        _set_phase("waiting_for_vllm", 3)  # noqa: F821

    vllm_base = vllm_endpoint.rstrip("/").rsplit("/v1", 1)[0]
    health = vllm_base + "/health"
    _wait_for_vllm(health, timeout_minutes=vllm_readiness_timeout_minutes)

    from speculators.train.distributed import (
        get_rank,
        get_world_size,
        is_distributed as speculators_is_distributed,
        maybe_setup_distributed,
    )
    import torch

    maybe_setup_distributed()
    rank = get_rank()
    is_distributed = speculators_is_distributed()

    if regenerate_responses:
        if rank == 0:
            dataset_name = _regenerate_responses(
                dataset_name, output_dir, vllm_endpoint, max_samples
            )
        if is_distributed:
            torch.distributed.barrier()
        if rank != 0:
            regen_output = os.path.join(output_dir, "regenerated_responses.jsonl")
            if os.path.exists(regen_output):
                dataset_name = regen_output

    if "_set_phase" in globals():
        _set_phase("preprocessing", 8)  # noqa: F821

    data_dir = os.path.join(output_dir, "data")
    _preprocess_dataset(
        verifier_model,
        dataset_name,
        data_dir,
        total_seq_len,
        max_samples,
        render_endpoint=vllm_base,
        preprocessing_kwargs=preprocessing_options,
    )

    if "_set_phase" in globals():
        _set_phase("setting_up_model", 12)  # noqa: F821

    from speculators.train.data import ArrowDataset, CollateFn
    from speculators.train.trainer import Trainer, TrainerConfig
    from torch.utils.data import DataLoader
    from torch.utils.data.distributed import DistributedSampler

    trainer_overrides = {k: v for k, v in extra_kwargs.items() if k in TrainerConfig._fields}

    model, verifier_config = _setup_eagle3_model(
        speculator_type=speculator_type,
        verifier_model=verifier_model,
        data_path=data_dir,
        draft_vocab_size=draft_vocab_size,
        num_layers=num_layers,
        ttt_steps=ttt_steps,
        norm_before_residual=norm_before_residual,
        norm_before_fc=norm_before_fc,
        embed_requires_grad=embed_requires_grad,
        target_layer_ids=target_layer_ids,
        is_distributed=is_distributed,
        rank=rank,
        model_kwargs=extra_kwargs,
    )

    max_len = total_seq_len
    hs_dtype = getattr(torch, hidden_states_dtype)
    # Eagle3 shifts hidden states by one position before collation; the DFlash
    # family (DFlash, DFlash2, DSpark) consumes them unshifted.
    preprocess_fn = None
    if speculator_type == "eagle3":
        from speculators.models.eagle3.data import shift_batch

        preprocess_fn = shift_batch
    collate_fn = CollateFn(
        max_len,
        verifier_config.hidden_size,
        num_target_layers=len(target_layer_ids) - 1,
        dtype=hs_dtype,
        preprocess=preprocess_fn,
    )

    train_dataset = ArrowDataset(
        max_len=max_len,
        datapath=data_dir,
        on_missing="generate",
        vllm_endpoint=vllm_endpoint,
        train_ratio=train_data_ratio,
        split="train",
        hidden_states_dtype=hs_dtype,
        request_timeout=request_timeout,
    )
    val_dataset = ArrowDataset(
        max_len=max_len,
        datapath=data_dir,
        on_missing="generate",
        vllm_endpoint=vllm_endpoint,
        train_ratio=train_data_ratio,
        split="val",
        hidden_states_dtype=hs_dtype,
        request_timeout=request_timeout,
    )

    world_size = get_world_size()
    rank = get_rank()

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank)
    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        sampler=train_sampler,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        sampler=val_sampler,
        collate_fn=collate_fn,
    )

    with contextlib.suppress(NameError):
        _set_steps_per_epoch(len(train_loader))  # noqa: F821

    model_trainer_kwargs = {
        "ttt_steps": ttt_steps,
        "ttt_step_loss_decay": 1.0,
        "loss_fn": "kl_div",
        "loss_implementation": "fused",
    }
    model_trainer_kwargs.update(extra_kwargs)
    train_call_kwargs, val_call_kwargs = type(model).get_trainer_kwargs(**model_trainer_kwargs)

    trainer_config_kwargs = {
        "lr": lr,
        "num_epochs": epochs,
        "save_path": output_dir,
        "resume_from_checkpoint": resume_from_checkpoint,
        "train_call_kwargs": train_call_kwargs,
        "val_call_kwargs": val_call_kwargs,
        "scheduler_type": scheduler_type,
        "scheduler_warmup_steps": scheduler_warmup_steps,
        "scheduler_total_steps": scheduler_total_steps,
        "scheduler_num_cosine_cycles": scheduler_num_cosine_cycles,
        "checkpoint_freq": checkpoint_freq,
        "save_best": save_best,
        "hidden_states_dtype": hs_dtype,
        "log_freq": log_freq,
    }
    trainer_config_kwargs.update(trainer_overrides)
    config = TrainerConfig(**trainer_config_kwargs)

    if resume_from_checkpoint and rank == 0:
        from pathlib import Path

        interrupted_path = Path(output_dir) / "interrupted"
        if interrupted_path.exists():
            import shutil

            shutil.rmtree(str(interrupted_path))
            print(
                f"[Kubeflow] Removed interrupted checkpoint at {interrupted_path}",
                flush=True,
            )
    if resume_from_checkpoint and is_distributed:
        torch.distributed.barrier()

    if "_set_phase" in globals():
        _set_phase("training", 15)  # noqa: F821

    trainer = Trainer(model, config, train_loader, val_loader)
    trainer.run_training()

    # Set config.json for inference (remove trailing layer, set target_hidden_size)
    _update_draft_config_for_inference(
        save_path=output_dir,
        target_hidden_size=verifier_config.hidden_size,
        speculator_type=speculator_type,
        target_layer_ids=target_layer_ids,
        rank=rank,
    )

    if "_set_phase" in globals():
        _set_phase("complete", 100)  # noqa: F821


def get_speculator_instrumentation_wrapper(
    metrics_port: int,
    mode: str,
    num_epochs: int = 0,
) -> str:
    """Generate self-contained instrumentation wrapper via inspect.getsource.

    Args:
        metrics_port: Port for HTTP metrics server.
        mode: Speculator mode string ("data_only", "train_only").
        num_epochs: Total training epochs.

    Returns:
        Python code as string with {{user_training_code}} placeholder.
    """
    instrumentation_code = inspect.getsource(_create_speculator_progression_instrumentation)
    instrumentation_code = textwrap.dedent(instrumentation_code)

    wrapper = f"""\
# =============================================================================
# Kubeflow SDK - Speculator Progression Tracking Instrumentation
# Generated by kubeflow.trainer.rhai.speculator
# =============================================================================

import os as _instr_os
_local_rank = int(_instr_os.environ.get("LOCAL_RANK", "0"))

print("[Kubeflow] Initializing speculator progression tracking", flush=True)

# Instrumentation function definition
{instrumentation_code}

if _local_rank == 0:
    # Initialize and apply instrumentation
    (
        _apply_progression_tracking,
        _start_data_progress_server,
        _,
        _mark_data_complete,
        _set_phase,
    ) = _create_speculator_progression_instrumentation(
        metrics_port={metrics_port},
        mode={mode!r},
        num_epochs={num_epochs},
    )
    _set_steps_per_epoch = _apply_progression_tracking()
    print("[Kubeflow] Speculator progression tracking enabled", flush=True)

# =============================================================================
# USER CODE
# =============================================================================

{{{{user_training_code}}}}"""

    return wrapper


def _render_speculator_training_script(trainer: SpeculativeDecodingTrainer) -> str:
    """Generate a training script via inspect.getsource().

    Builds the script by composing shared pieces based on what each mode needs:
    - DATA_ONLY: data extraction only
    - TRAIN_ONLY: training only
    - OFFLINE: data extraction then training (both calls sequentially)

    Args:
        trainer: SpeculativeDecodingTrainer configuration.

    Returns:
        Python source code string for the training script.
    """
    import base64
    import inspect
    from pathlib import Path
    import textwrap

    from kubeflow.trainer.rhai.utils import parse_output_dir_uri

    resolved_output_dir, _ = parse_output_dir_uri(trainer.output_dir)

    needs_data = trainer.mode in (SpeculatorMode.DATA_ONLY, SpeculatorMode.OFFLINE)
    needs_train = trainer.mode in (SpeculatorMode.TRAIN_ONLY, SpeculatorMode.OFFLINE)

    cfg = trainer.config or SpeculatorConfig()

    from kubeflow.trainer.rhai.constants import EXTRACTION_INCOMPLETE_MARKER

    script = (
        "import logging\n"
        "import os\n"
        "_speculators_logger = logging.getLogger('speculators')\n"
        "_speculators_logger.setLevel(logging.INFO)\n"
        "if not _speculators_logger.handlers:\n"
        "    _handler = logging.StreamHandler()\n"
        "    class _Rank0Filter(logging.Filter):\n"
        "        def filter(self, record):\n"
        "            return int(os.environ.get('LOCAL_RANK', 0)) == 0\n"
        "    _handler.addFilter(_Rank0Filter())\n"
        "    _speculators_logger.addHandler(_handler)\n\n"
        f"EXTRACTION_INCOMPLETE_MARKER = {EXTRACTION_INCOMPLETE_MARKER!r}\n\n"
    )

    needs_online = trainer.mode == SpeculatorMode.ONLINE

    needs_vllm_helper = needs_data or needs_online
    needs_preprocess_helper = needs_data or needs_online
    needs_model_helper = needs_train or needs_online

    if needs_vllm_helper:
        script += textwrap.dedent(inspect.getsource(_wait_for_vllm))
        script += "\n\n"

    if needs_preprocess_helper:
        script += textwrap.dedent(inspect.getsource(_preprocess_dataset))
        script += "\n\n"

    if needs_model_helper:
        script += textwrap.dedent(inspect.getsource(_setup_eagle3_model))
        script += "\n\n"
        script += textwrap.dedent(inspect.getsource(_update_draft_config_for_inference))
        script += "\n\n"

    needs_regen = needs_data or needs_online

    if needs_regen:
        script += textwrap.dedent(inspect.getsource(_regenerate_responses))
        script += "\n\n"

    if needs_data:
        datagen_script_path = Path(__file__).parent / "scripts" / "generate_offline_data.py"
        datagen_script_b64 = base64.b64encode(datagen_script_path.read_bytes()).decode("ascii")
        script += f"_DATAGEN_SCRIPT_B64 = {datagen_script_b64!r}\n\n"
        script += textwrap.dedent(inspect.getsource(_speculator_data_only))

    if needs_train:
        script += textwrap.dedent(inspect.getsource(_speculator_train_only))

    if needs_online:
        script += textwrap.dedent(inspect.getsource(_speculator_online))

    if trainer.verifier_model.startswith(PVC_URI_SCHEME):
        resolved_verifier_model, _ = parse_output_dir_uri(trainer.verifier_model)
    else:
        resolved_verifier_model = trainer.verifier_model

    if trainer.dataset_name and trainer.dataset_name.startswith(PVC_URI_SCHEME):
        resolved_dataset_name, _ = parse_output_dir_uri(trainer.dataset_name)
    else:
        resolved_dataset_name = trainer.dataset_name

    if trainer.hidden_states_path and trainer.hidden_states_path.startswith(PVC_URI_SCHEME):
        resolved_hidden_states, _ = parse_output_dir_uri(trainer.hidden_states_path)
    elif trainer.hidden_states_path:
        resolved_hidden_states = trainer.hidden_states_path
    else:
        resolved_hidden_states = resolved_output_dir

    if trainer.data_path and trainer.data_path.startswith(PVC_URI_SCHEME):
        resolved_data_path, _ = parse_output_dir_uri(trainer.data_path)
    elif trainer.data_path:
        resolved_data_path = trainer.data_path
    else:
        resolved_data_path = resolved_output_dir

    from kubeflow.trainer.rhai.constants import VLLM_SIDECAR_ENDPOINT

    _uses_external_vllm = trainer.vllm_endpoint is not None
    data_vllm_endpoint = trainer.vllm_endpoint if _uses_external_vllm else VLLM_SIDECAR_ENDPOINT

    offline_hs_path = resolved_hidden_states if _uses_external_vllm else None

    offline_train_hs_path = resolved_hidden_states

    data_call = (
        f"_speculator_data_only(\n"
        f"    verifier_model={resolved_verifier_model!r},\n"
        f"    dataset_name={resolved_dataset_name!r},\n"
        f"    save_path={resolved_output_dir!r},\n"
        f"    total_seq_len={trainer.total_seq_len!r},\n"
        f"    max_samples={trainer.max_samples!r},\n"
        f"    preprocessing_kwargs={cfg.preprocessing_kwargs.to_dict()!r},\n"
        f"    vllm_endpoint={data_vllm_endpoint!r},\n"
        f"    concurrency={cfg.datagen_concurrency!r},\n"
        f"    regenerate_responses={trainer.regenerate_responses!r},\n"
        f"    hidden_states_path={offline_hs_path!r},\n"
        f"    vllm_readiness_timeout_minutes={trainer.vllm_readiness_timeout_minutes!r},\n"
        f")\n"
    )

    train_call = (
        f"_speculator_train_only(\n"
        f"    verifier_model={resolved_verifier_model!r},\n"
        f"    data_path={resolved_data_path!r},\n"
        f"    hidden_states_path={offline_train_hs_path!r},\n"
        f"    save_path={resolved_output_dir!r},\n"
        f"    epochs={trainer.epochs!r},\n"
        f"    lr={trainer.lr!r},\n"
        f"    total_seq_len={trainer.total_seq_len!r},\n"
        f"    draft_vocab_size={trainer.draft_vocab_size!r},\n"
        f"    hidden_states_dtype={cfg.hidden_states_dtype!r},\n"
        f"    speculator_type={trainer.speculator_type.value!r},\n"
        f"    num_layers={cfg.num_layers!r},\n"
        f"    ttt_steps={cfg.ttt_steps!r},\n"
        f"    norm_before_residual={cfg.norm_before_residual!r},\n"
        f"    norm_before_fc={cfg.norm_before_fc!r},\n"
        f"    embed_requires_grad={cfg.embed_requires_grad!r},\n"
        f"    scheduler_type={cfg.scheduler_type!r},\n"
        f"    scheduler_warmup_steps={cfg.scheduler_warmup_steps!r},\n"
        f"    scheduler_total_steps={cfg.scheduler_total_steps!r},\n"
        f"    scheduler_num_cosine_cycles={cfg.scheduler_num_cosine_cycles!r},\n"
        f"    checkpoint_freq={cfg.checkpoint_freq!r},\n"
        f"    save_best={cfg.save_best!r},\n"
        f"    log_freq={cfg.log_freq!r},\n"
        f"    resume_from_checkpoint={cfg.resume_from_checkpoint!r},\n"
        f"    from_pretrained={cfg.from_pretrained!r},\n"
        f"    target_layer_ids={cfg.target_layer_ids!r},\n"
        f"    training_kwargs={cfg.training_kwargs.to_dict()!r},\n"
        f")\n"
    )

    online_call = (
        f"_speculator_online(\n"
        f"    verifier_model={resolved_verifier_model!r},\n"
        f"    dataset_name={resolved_dataset_name!r},\n"
        f"    output_dir={resolved_output_dir!r},\n"
        f"    epochs={trainer.epochs!r},\n"
        f"    lr={trainer.lr!r},\n"
        f"    total_seq_len={trainer.total_seq_len!r},\n"
        f"    draft_vocab_size={trainer.draft_vocab_size!r},\n"
        f"    max_samples={trainer.max_samples!r},\n"
        f"    preprocessing_kwargs={cfg.preprocessing_kwargs.to_dict()!r},\n"
        f"    hidden_states_dtype={cfg.hidden_states_dtype!r},\n"
        f"    speculator_type={trainer.speculator_type.value!r},\n"
        f"    num_layers={cfg.num_layers!r},\n"
        f"    ttt_steps={cfg.ttt_steps!r},\n"
        f"    norm_before_residual={cfg.norm_before_residual!r},\n"
        f"    norm_before_fc={cfg.norm_before_fc!r},\n"
        f"    embed_requires_grad={cfg.embed_requires_grad!r},\n"
        f"    scheduler_type={cfg.scheduler_type!r},\n"
        f"    scheduler_warmup_steps={cfg.scheduler_warmup_steps!r},\n"
        f"    scheduler_total_steps={cfg.scheduler_total_steps!r},\n"
        f"    scheduler_num_cosine_cycles={cfg.scheduler_num_cosine_cycles!r},\n"
        f"    checkpoint_freq={cfg.checkpoint_freq!r},\n"
        f"    save_best={cfg.save_best!r},\n"
        f"    log_freq={cfg.log_freq!r},\n"
        f"    resume_from_checkpoint={cfg.resume_from_checkpoint!r},\n"
        f"    regenerate_responses={trainer.regenerate_responses!r},\n"
        f"    from_pretrained={cfg.from_pretrained!r},\n"
        f"    target_layer_ids={cfg.target_layer_ids!r},\n"
        f"    training_kwargs={cfg.training_kwargs.to_dict()!r},\n"
        f"    vllm_endpoint={VLLM_SIDECAR_ENDPOINT!r},\n"
        f"    vllm_readiness_timeout_minutes={trainer.vllm_readiness_timeout_minutes!r},\n"
        f")\n"
    )

    if trainer.mode == SpeculatorMode.DATA_ONLY:
        script += f"\n{data_call}"

    elif trainer.mode == SpeculatorMode.TRAIN_ONLY:
        script += f"\n{train_call}"

    elif trainer.mode == SpeculatorMode.OFFLINE:
        script += f"\n{data_call}"
        script += f"\n{train_call}"

    elif trainer.mode == SpeculatorMode.ONLINE:
        script += f"\n{online_call}"

    return script


def _build_install_snippet(
    packages_to_install: list[str] | None,
    pip_index_urls: list[str],
) -> str:
    """Build the shell snippet to install Python packages if requested."""
    if not packages_to_install:
        return ""
    return k8s_utils.get_script_for_python_packages(
        packages_to_install,
        pip_index_urls,
    )


def _get_command_from_runtime(
    runtime: types.Runtime,
    func_code: str,
    func_file: str,
    install_snippet: str,
) -> list[str]:
    """Build command using runtime's command template.

    Args:
        runtime: Runtime configuration with command template.
        func_code: The training function code to execute.
        func_file: The filename to write the code to.
        install_snippet: Package installation script to prepend.

    Returns:
        Command list ready for trainer_crd.command.
    """
    command = []
    for c in runtime.trainer.command:
        if "{func_file}" in c:
            exec_script = c.format(func_code=func_code, func_file=func_file)
            if install_snippet:
                exec_script = install_snippet + exec_script
            command.append(exec_script)
        else:
            command.append(c)
    return command


def apply_speculator_sidecar_overrides(
    trainer: SpeculativeDecodingTrainer,
    runtime_patches: list,
) -> list:
    """Configure the vLLM sidecar init container via runtime patches.

    Sets environment variables, shared-memory volume, and PVC volume mount on the
    ``vllm-sidecar`` init container defined in the ClusterTrainingRuntime. Configured
    speculative options are merged into the runtime's extraction defaults and serialized
    as JSON in ``SPECULATOR_VLLM_SPECULATIVE_CONFIG`` through the RuntimePatch
    environment-variable path. Hermes-FC response regeneration enables Hermes tool-call
    parsing on the managed sidecar; other datasets leave tool calling disabled.

    Args:
        trainer: SpeculativeDecodingTrainer with model path, GPU settings, and output_dir.
        runtime_patches: Existing runtime patches list (mutated in place).

    Returns:
        Updated runtime_patches list.
    """
    from kubeflow.trainer.rhai.constants import (
        CHECKPOINT_MOUNT_PATH,
        CHECKPOINT_VOLUME_NAME,
        VLLM_SIDECAR_CONTAINER_NAME,
    )
    from kubeflow.trainer.rhai.utils import (
        RUNTIME_PATCH_MANAGER,
        _get_pod_spec_from_runtime_patch,
        parse_output_dir_uri,
    )

    if trainer.output_dir.startswith(PVC_URI_SCHEME):
        resolved_output_dir, _ = parse_output_dir_uri(trainer.output_dir)
    else:
        resolved_output_dir = trainer.output_dir
    hs_path = f"{resolved_output_dir}/hidden_states"

    sdk_patch = None
    for patch in runtime_patches:
        if patch.get("manager") == RUNTIME_PATCH_MANAGER:
            sdk_patch = patch
            break

    if sdk_patch is None:
        sdk_patch = {"manager": RUNTIME_PATCH_MANAGER}
        runtime_patches.append(sdk_patch)

    pod_spec = _get_pod_spec_from_runtime_patch(sdk_patch)

    init_containers = pod_spec.setdefault("initContainers", [])
    shm_volume = {
        "name": "vllm-shm",
        "emptyDir": {"medium": "Memory", "sizeLimit": "2Gi"},
    }
    volumes = pod_spec.setdefault("volumes", [])
    for index, volume in enumerate(volumes):
        if volume.get("name") == shm_volume["name"]:
            volumes[index] = shm_volume
            break
    else:
        volumes.append(shm_volume)

    if trainer.verifier_model.startswith(PVC_URI_SCHEME):
        resolved_verifier, _ = parse_output_dir_uri(trainer.verifier_model)
    else:
        resolved_verifier = trainer.verifier_model

    cfg = trainer.config or SpeculatorConfig()

    layer_ids_str = ",".join(str(lid) for lid in (cfg.target_layer_ids or []))

    vllm_gpu_count = int((trainer.vllm_resources or {}).get("nvidia.com/gpu", 1))

    sidecar_env = [
        {"name": "SPECULATOR_VERIFIER_MODEL", "value": resolved_verifier},
        {"name": "SPECULATOR_HS_PATH", "value": hs_path},
        {
            "name": "SPECULATOR_GPU_MEM_UTIL",
            "value": str(trainer.vllm_gpu_memory_utilization),
        },
        {"name": "SPECULATOR_VLLM_GPU_COUNT", "value": str(vllm_gpu_count)},
        {"name": "SPECULATOR_TARGET_LAYER_IDS", "value": layer_ids_str},
    ]

    if trainer.regenerate_responses and trainer.dataset_name == "hermes-fc":
        sidecar_env.extend(
            [
                {"name": "SPECULATOR_VLLM_ENABLE_AUTO_TOOL_CHOICE", "value": "true"},
                {"name": "SPECULATOR_VLLM_TOOL_CALL_PARSER", "value": "hermes"},
            ]
        )

    if trainer.vllm_max_model_len is not None:
        sidecar_env.append(
            {
                "name": "SPECULATOR_MAX_MODEL_LEN",
                "value": str(trainer.vllm_max_model_len),
            }
        )

    if cfg.vllm_speculative_config is not None:
        # Eagle3 saves its aux hidden-state layer ids under a different config key
        # than the DFlash family; keep in sync with _update_draft_config_for_inference's
        # aux_layer_config_keys.
        aux_layer_config_keys = {
            "eagle3": "eagle_aux_hidden_state_layer_ids",
            "dflash": "aux_hidden_state_layer_ids",
            "dflash2": "aux_hidden_state_layer_ids",
            "dspark": "aux_hidden_state_layer_ids",
        }
        layer_key = aux_layer_config_keys.get(
            trainer.speculator_type.value, "aux_hidden_state_layer_ids"
        )
        speculative_config: dict[str, Any] = {
            "method": "extract_hidden_states",
            "num_speculative_tokens": 1,
            "draft_model_config": {"hf_config": {layer_key: list(cfg.target_layer_ids or [])}},
        }
        vllm_overrides = cfg.vllm_speculative_config.to_dict()
        vllm_overrides.pop("num_speculative_tokens", None)
        _merge_speculative_config(speculative_config, vllm_overrides)
        sidecar_env.append(
            {
                "name": "SPECULATOR_VLLM_SPECULATIVE_CONFIG",
                "value": json.dumps(speculative_config),
            }
        )

    if trainer.env and "HF_TOKEN" in trainer.env:
        sidecar_env.append({"name": "HF_TOKEN", "value": trainer.env["HF_TOKEN"]})

    sidecar_override = {
        "name": VLLM_SIDECAR_CONTAINER_NAME,
        "env": sidecar_env,
    }
    if trainer.vllm_resources:
        sidecar_resources = {k: str(v) for k, v in trainer.vllm_resources.items()}
        sidecar_override["resources"] = {
            "limits": sidecar_resources,
            "requests": sidecar_resources,
        }
    sidecar_volume_mounts = []
    if trainer.output_dir.startswith(PVC_URI_SCHEME):
        sidecar_volume_mounts.append(
            {
                "name": CHECKPOINT_VOLUME_NAME,
                "mountPath": CHECKPOINT_MOUNT_PATH,
                "readOnly": False,
            }
        )
    sidecar_volume_mounts.append({"name": shm_volume["name"], "mountPath": "/dev/shm"})
    sidecar_override["volumeMounts"] = sidecar_volume_mounts
    init_containers.append(sidecar_override)

    return runtime_patches


def get_trainer_cr_from_speculator_trainer(
    runtime: types.Runtime,
    trainer: SpeculativeDecodingTrainer,
    initializer: types.Initializer | None = None,
) -> models.TrainerV1alpha1Trainer:
    """Build Trainer CRD for SpeculativeDecodingTrainer.

    Args:
        runtime: Runtime configuration.
        trainer: SpeculativeDecodingTrainer configuration.
        initializer: Optional initializer configuration.

    Returns:
        Trainer CRD spec.
    """
    if trainer.mode == SpeculatorMode.DATA_ONLY:
        runtime.trainer.set_command(constants.DEFAULT_COMMAND)
    else:
        runtime.trainer.set_command(constants.TORCH_COMMAND)

    trainer_crd = models.TrainerV1alpha1Trainer()

    if trainer.training_resources:
        trainer_crd.resources_per_node = k8s_utils.get_resources_per_node(
            trainer.training_resources
        )

    install_snippet = _build_install_snippet(trainer.packages_to_install, trainer.pip_index_urls)

    func_code = _render_speculator_training_script(trainer)
    func_file = "speculator_train.py"

    if trainer.enable_progression_tracking:
        wrapper_code = get_speculator_instrumentation_wrapper(
            metrics_port=trainer.metrics_port,
            mode=trainer.mode.value,
            num_epochs=trainer.epochs,
        )
        func_code = wrapper_code.replace("{{user_training_code}}", func_code)

    trainer_crd.command = _get_command_from_runtime(
        runtime=runtime,
        func_code=func_code,
        func_file=func_file,
        install_snippet=install_snippet,
    )

    trainer_crd.env = (
        [models.IoK8sApiCoreV1EnvVar(name=k, value=v) for k, v in trainer.env.items()]
        if trainer.env
        else None
    )

    return trainer_crd
