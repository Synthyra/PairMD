"""Strict Pydantic v2 schemas for PairMD PR experiment queue specifications and metric receipts."""

from __future__ import annotations

import yaml

from pathlib import Path
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


class BackboneConfig(BaseModel):
    """Hyperparameters for the shared frozen-ESMC-300 interleaved self/cross-attention backbone."""

    model_config = ConfigDict(extra="forbid")

    lm_width: int = Field(default=960, ge=1)
    struct_width: int = Field(default=256, ge=1)
    d_model: int = Field(default=256, ge=32)
    d_pair: int = Field(default=32, ge=8)
    num_layers: int = Field(default=4, ge=1, le=24)
    num_heads: int = Field(default=8, ge=1)
    dropout: float = Field(default=0.15, ge=0.0, lt=0.8)
    use_null_sink: bool = True


class TrainingConfig(BaseModel):
    """Training hyperparameters and resource settings for one queued experiment."""

    model_config = ConfigDict(extra="forbid")

    epochs: int = Field(default=20, ge=1)
    batch_tokens: int = Field(default=4096, ge=128)
    max_batch_size: int = Field(default=16, ge=1)
    lr: float = Field(default=3e-4, gt=0.0)
    weight_decay: float = Field(default=1e-2, ge=0.0)
    grad_clip: float = Field(default=1.0, gt=0.0)
    use_bf16: bool = True
    num_workers: int = Field(default=2, ge=0)
    pilot_steps: int = Field(default=20, ge=1)
    early_stop_patience: int = Field(default=5, ge=1)


class Tier2Config(BaseModel):
    """Conservative CG-MLFF hyperparameters (Tier 2)."""

    model_config = ConfigDict(extra="forbid")

    representation: Literal["ca", "ca_sc"] = "ca"
    hidden_dim: int = Field(default=128, ge=32)
    num_interactions: int = Field(default=3, ge=1, le=8)
    cutoff_angstrom: float = Field(default=12.0, gt=4.0, le=25.0)
    num_rbf: int = Field(default=24, ge=8)
    force_weight: float = Field(default=1.0, ge=0.0)
    dsm_weight: float = Field(default=0.5, ge=0.0)
    dsm_sigma_min: float = Field(default=0.05, gt=0.0)
    dsm_sigma_max: float = Field(default=1.5, gt=0.0)


class Tier3Config(BaseModel):
    """SE(3) rigid-frame conditional flow-matching propagator hyperparameters (Tier 3)."""

    model_config = ConfigDict(extra="forbid")

    hidden_dim: int = Field(default=256, ge=32)
    num_ipa_layers: int = Field(default=4, ge=1, le=12)
    num_heads: int = Field(default=8, ge=1)
    num_query_points: int = Field(default=4, ge=1)
    num_value_points: int = Field(default=8, ge=1)
    ode_steps: int = Field(default=20, ge=2, le=200)
    trans_loss_weight: float = Field(default=1.0, gt=0.0)
    rot_loss_weight: float = Field(default=0.5, gt=0.0)
    aux_dist_weight: float = Field(default=0.2, ge=0.0)


class ExperimentSpec(BaseModel):
    """Declarative PR experiment specification validated before GPU execution."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_\-]{2,79}$")
    title: str = Field(min_length=5, max_length=160)
    author: str = Field(min_length=2, max_length=80)
    hypothesis: str = Field(min_length=20, max_length=1000)
    kill_gate: str = Field(min_length=10, max_length=500)
    model_tier: Literal["baselines", "tier1_surrogate", "tier2_cg_mlff", "tier3_se3_propagator"]
    dataset_repo: str = Field(default="Synthyra/PairMD-Starter")
    dataset_revision: str = Field(min_length=4, max_length=64)
    split_id: str = Field(default="unified_c30_interface_v1")
    seed: int = Field(default=42, ge=0)
    compute_notes: str = Field(min_length=5, max_length=300)
    wandb_project: str = Field(default="pairmd")
    backbone: BackboneConfig = Field(default_factory=BackboneConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    tier2: Tier2Config = Field(default_factory=Tier2Config)
    tier3: Tier3Config = Field(default_factory=Tier3Config)


class MetricReceipt(BaseModel):
    """Immutable result summary committed to results/<experiment_id>/metrics.json."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    model_tier: str
    split_id: str
    dataset_repo: str
    dataset_revision: str
    seed: int
    git_sha: str
    wandb_url: str | None = None
    gpu_hours: float = Field(ge=0.0)
    trainable_params: int = Field(ge=0)
    selected_epoch: int = Field(ge=0)
    validation: dict[str, Any]
    test: dict[str, Any]
    physical_validity: dict[str, Any] = Field(default_factory=dict)
    symmetry_check: dict[str, float] = Field(default_factory=dict)
    notes: str = ""


def load_experiment_spec(path: Path) -> ExperimentSpec:
    """Parse and strictly validate a YAML experiment specification."""
    if not path.is_file():
        raise FileNotFoundError(f"Experiment spec not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Experiment spec must be a YAML mapping: {path}")
    return ExperimentSpec.model_validate(raw)
