"""Configuration loading and validation for the FL experiment tool.

This module parses YAML into dataclasses, resolves relative paths, and enforces
basic validation. It supports upstream train/global-test inputs, poisoning toggles, and synthetic fallback.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


class ConfigError(Exception):
    """Raised when the configuration is invalid."""


@dataclass
class DataConfig:
    train_dir: Path
    train_pattern: str
    label_column: str
    feature_columns: List[str] = field(default_factory=list)
    shuffle: bool = True
    split_seed: int = 123  # used when chunking a single file across clients
    loader: str = "pandas"  # pandas | ml_stream
    global_test_dir: Optional[Path] = None
    global_test_pattern: Optional[str] = None
    stage_family_tests: bool = False  # optionally write per-family test files for diagnostics

    def validate(self) -> None:
        if not self.label_column:
            raise ConfigError("data.label_column must be set.")
        if not self.train_pattern:
            raise ConfigError("data.train_pattern must be set.")
        if self.split_seed is None:
            raise ConfigError("data.split_seed must be set.")
        if self.loader not in ("pandas", "ml_stream"):
            raise ConfigError("data.loader must be 'pandas' or 'ml_stream'.")


@dataclass
class PoisonConfig:
    enabled: bool = False
    client_ids: List[int] = field(default_factory=list)
    flip_ratio: float = 0.1

    def validate(self, num_clients: int) -> None:
        if self.flip_ratio < 0.0 or self.flip_ratio > 1.0:
            raise ConfigError(f"poison.flip_ratio must be between 0 and 1 (got {self.flip_ratio}).")
        if not self.enabled:
            return
        for cid in self.client_ids:
            if cid < 0 or cid >= num_clients:
                raise ConfigError(f"poison.client_ids contains invalid id {cid} (num_clients={num_clients}).")


@dataclass
class ClientsConfig:
    num_clients: int
    devices_per_client: str = "even_round_robin"
    poison: PoisonConfig = field(default_factory=PoisonConfig)

    def validate(self) -> None:
        if self.num_clients <= 0:
            raise ConfigError("clients.num_clients must be > 0.")
        if self.devices_per_client != "even_round_robin":
            warnings.warn(f"Unknown devices_per_client strategy '{self.devices_per_client}', proceeding anyway.")
        self.poison.validate(num_clients=self.num_clients)


@dataclass
class FLConfig:
    algorithm: str = "fedavg"
    rounds: int = 5
    local_epochs: int = 1
    batch_size: int = 64
    lr: float = 0.001
    optimizer: str = "sgd"
    optimizer_params: Dict[str, Any] = field(default_factory=dict)
    scheduler: Dict[str, Any] = field(default_factory=dict)
    grad_clip_norm: Optional[float] = None
    proximal_mu: float = 0.0
    server_optimizer: Any = field(default_factory=dict)

    def validate(self) -> None:
        if self.algorithm != "fedavg":
            warnings.warn(f"Unrecognized algorithm '{self.algorithm}', only 'fedavg' is tested in this scaffold.")
        for name in ("rounds", "local_epochs", "batch_size"):
            value = getattr(self, name)
            if value <= 0:
                raise ConfigError(f"fl.{name} must be > 0 (got {value}).")
        if self.lr <= 0:
            raise ConfigError(f"fl.lr must be > 0 (got {self.lr}).")
        if self.optimizer not in ("sgd", "adam"):
            warnings.warn(f"Unknown optimizer '{self.optimizer}', expected 'sgd' or 'adam'.")
        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0:
            raise ConfigError("fl.grad_clip_norm must be > 0 when set.")
        if self.proximal_mu < 0:
            raise ConfigError("fl.proximal_mu must be >= 0.")
        opt_cfg = self.server_optimizer or {}
        if isinstance(opt_cfg, str):
            opt_type = opt_cfg.lower()
        elif isinstance(opt_cfg, dict):
            opt_type = str(opt_cfg.get("type", "fedavg")).lower()
        else:
            warnings.warn("fl.server_optimizer must be a string or mapping; defaulting to fedavg.")
            opt_type = "fedavg"
        if opt_type not in ("fedavg", "fedavgm", "fedadam"):
            warnings.warn(f"Unknown server optimizer '{opt_type}', expected fedavg, fedavgm, or fedadam.")
        if isinstance(opt_cfg, dict):
            try:
                lr = float(opt_cfg.get("lr", 1.0))
                if lr <= 0:
                    raise ConfigError("fl.server_optimizer.lr must be > 0.")
                if opt_type == "fedavgm":
                    momentum = float(opt_cfg.get("momentum", 0.9))
                    if not (0.0 <= momentum < 1.0):
                        raise ConfigError("fl.server_optimizer.momentum must be in [0, 1).")
                if opt_type == "fedadam":
                    beta1 = float(opt_cfg.get("beta1", 0.9))
                    beta2 = float(opt_cfg.get("beta2", 0.999))
                    if not (0.0 <= beta1 < 1.0):
                        raise ConfigError("fl.server_optimizer.beta1 must be in [0, 1).")
                    if not (0.0 <= beta2 < 1.0):
                        raise ConfigError("fl.server_optimizer.beta2 must be in [0, 1).")
            except ValueError as exc:
                raise ConfigError(f"Invalid fl.server_optimizer parameters: {exc}") from exc


@dataclass
class ModelConfig:
    input_dim: int
    ae_hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    ae_latent_dim: int = 64
    ae_dropout: float = 0.2

    def validate(self) -> None:
        if self.input_dim <= 0:
            raise ConfigError("model.input_dim must be > 0.")
        if not self.ae_hidden_dims or any(int(h) <= 0 for h in self.ae_hidden_dims):
            raise ConfigError("model.ae_hidden_dims must contain positive integers.")
        if self.ae_latent_dim <= 0:
            raise ConfigError("model.ae_latent_dim must be > 0.")
        if self.ae_dropout < 0 or self.ae_dropout >= 1:
            raise ConfigError("model.ae_dropout must be in [0, 1).")


@dataclass
class OrchestrationConfig:
    server_port: int = 8080
    resources: Dict[str, Any] = field(default_factory=lambda: {"cpu": "1.0", "gpu": None})
    timeout_per_round_sec: int = 600

    def validate(self) -> None:
        if self.server_port <= 0 or self.server_port > 65535:
            raise ConfigError(f"orchestration.server_port must be between 1 and 65535 (got {self.server_port}).")
        if self.timeout_per_round_sec <= 0:
            raise ConfigError("orchestration.timeout_per_round_sec must be > 0.")


@dataclass
class ArtifactsConfig:
    save_global_every: int = 1
    save_clients_every: Optional[int] = None  # None/False disables

    def validate(self) -> None:
        if self.save_global_every <= 0:
            raise ConfigError("artifacts.save_global_every must be > 0.")
        if self.save_clients_every is False:
            self.save_clients_every = None
        if self.save_clients_every is not None and self.save_clients_every <= 0:
            raise ConfigError("artifacts.save_clients_every must be > 0 when set.")


@dataclass
class SyntheticDataConfig:
    enabled: bool = True
    num_devices: int = 4
    samples_per_device: int = 500
    num_features: int = 128
    class_balance: float = 0.5

    def validate(self) -> None:
        if self.num_devices <= 0:
            raise ConfigError("synthetic_data.num_devices must be > 0.")
        if self.samples_per_device <= 0:
            raise ConfigError("synthetic_data.samples_per_device must be > 0.")
        if self.num_features <= 0:
            raise ConfigError("synthetic_data.num_features must be > 0.")
        if self.class_balance < 0.0 or self.class_balance > 1.0:
            raise ConfigError("synthetic_data.class_balance must be between 0 and 1.")


@dataclass
class AnomalyConfig:
    enabled: bool = True
    label_mode: str = "contains"  # contains | percentage
    val_ratio: float = 0.1
    stratify_val_split: bool = False
    augment_val_from_test: bool = False  # copy per-device samples from global test into val splits
    augment_val_fraction: float = 0.1
    target_fpr: float = 0.01
    threshold_from_global_test: bool = False  # when true, derive thresholds from global test instead of client val
    threshold_split_ratio: float = 0.0  # optional holdout fraction when deriving thresholds from global test
    threshold_split_per_device: bool = False  # when true, split global test per device before thresholding
    label_binarize_cutoff: float = 0.0
    columns_to_drop: List[str] = field(default_factory=lambda: ["deviceid", "flowid", "windowid", "window_label"])

    def validate(self) -> None:
        if self.label_mode not in ("contains", "percentage"):
            raise ConfigError("anomaly.label_mode must be 'contains' or 'percentage'.")
        if self.val_ratio < 0.0 or self.val_ratio >= 1.0:
            raise ConfigError("anomaly.val_ratio must be in [0, 1).")
        if not isinstance(self.stratify_val_split, bool):
            raise ConfigError("anomaly.stratify_val_split must be a boolean.")
        if self.augment_val_fraction < 0.0 or self.augment_val_fraction > 1.0:
            raise ConfigError("anomaly.augment_val_fraction must be between 0 and 1.")
        if self.target_fpr <= 0.0 or self.target_fpr >= 1.0:
            raise ConfigError("anomaly.target_fpr must be between 0 and 1.")
        if self.threshold_split_ratio < 0.0 or self.threshold_split_ratio >= 1.0:
            raise ConfigError("anomaly.threshold_split_ratio must be in [0, 1).")
        if not isinstance(self.threshold_split_per_device, bool):
            raise ConfigError("anomaly.threshold_split_per_device must be a boolean.")
        if not isinstance(self.columns_to_drop, list):
            raise ConfigError("anomaly.columns_to_drop must be a list of column names.")
        if not isinstance(self.augment_val_from_test, bool):
            raise ConfigError("anomaly.augment_val_from_test must be a boolean.")
        if not isinstance(self.threshold_from_global_test, bool):
            raise ConfigError("anomaly.threshold_from_global_test must be a boolean.")


@dataclass
@dataclass
class ComparisonConfig:
    enabled: bool = True
    baseline_dir: Path = Path("./tmp")
    baseline_slice_key: str = "all"
    baseline_scenario: str = "balanced"
    threshold_variant: str = "balanced"  # which FL threshold to compare against (balanced|high_tpr|low_fpr)
    per_family_eval: bool = False  # evaluate FL per-family when per-family test files exist
    use_family_thresholds: bool = False  # compute per-family thresholds for comparison eval

    def validate(self) -> None:
        if not self.baseline_slice_key:
            raise ConfigError("comparison.baseline_slice_key must be set.")
        if not self.baseline_scenario:
            raise ConfigError("comparison.baseline_scenario must be set.")
        if not self.threshold_variant:
            raise ConfigError("comparison.threshold_variant must be set.")


@dataclass
class EarlyStoppingConfig:
    enabled: bool = True
    track_best_if_disabled: bool = True
    monitor: str = "auroc"  # auroc, aupr, or val_loss
    mode: str = "max"  # "max" for auroc/aupr, "min" for val_loss
    min_delta: float = 0.001
    patience: int = 5
    min_rounds: int = 10
    restore_best: bool = True

    def validate(self) -> None:
        if self.monitor not in ("auroc", "aupr", "val_loss"):
            raise ConfigError("early_stopping.monitor must be 'auroc', 'aupr', or 'val_loss'.")
        if self.mode not in ("max", "min"):
            raise ConfigError("early_stopping.mode must be 'max' or 'min'.")
        if self.monitor == "val_loss" and self.mode != "min":
            raise ConfigError("early_stopping.mode must be 'min' when monitor is 'val_loss'.")
        if not isinstance(self.track_best_if_disabled, bool):
            raise ConfigError("early_stopping.track_best_if_disabled must be a boolean.")
        if self.min_delta < 0:
            raise ConfigError("early_stopping.min_delta must be >= 0.")
        if self.patience <= 0:
            raise ConfigError("early_stopping.patience must be > 0.")
        if self.min_rounds <= 0:
            raise ConfigError("early_stopping.min_rounds must be > 0.")


@dataclass
class UpdateDetectionDetectionOnlyConfig:
    enabled: bool = False
    model_path: Optional[Path] = None
    metrics_path: Optional[Path] = None
    threshold_override: Optional[float] = None

    def validate(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigError("update_detection.detection_only.enabled must be a boolean.")
        if self.threshold_override is not None and self.threshold_override < 0:
            raise ConfigError("update_detection.detection_only.threshold_override must be >= 0 when set.")
        if not self.enabled:
            return
        if self.model_path is None:
            raise ConfigError("update_detection.detection_only.model_path must be set when detection_only.enabled=true.")
        if self.metrics_path is None and self.threshold_override is None:
            raise ConfigError(
                "update_detection.detection_only.metrics_path or threshold_override must be set when detection_only.enabled=true."
            )


@dataclass
class UpdateDetectionDataConfig:
    normal_dir: Optional[Path] = None
    normal_pattern: str = ""
    update_dir: Optional[Path] = None
    update_pattern: str = ""
    label_column: Optional[str] = None
    loader: Optional[str] = None

    def validate(self, *, enabled: bool) -> None:
        if not enabled:
            return
        if self.normal_dir is None:
            raise ConfigError("update_detection.data.normal_dir must be set when update_detection.enabled=true.")
        if not self.normal_pattern:
            raise ConfigError("update_detection.data.normal_pattern must be set when update_detection.enabled=true.")
        if self.update_dir is None:
            raise ConfigError("update_detection.data.update_dir must be set when update_detection.enabled=true.")
        if not self.update_pattern:
            raise ConfigError("update_detection.data.update_pattern must be set when update_detection.enabled=true.")
        if not self.label_column:
            raise ConfigError("update_detection.data.label_column must be set when update_detection.enabled=true.")
        if self.loader and self.loader not in ("pandas", "ml_stream"):
            raise ConfigError("update_detection.data.loader must be 'pandas' or 'ml_stream' when set.")


@dataclass
class UpdateDetectionInjectionConfig:
    update_round: int = 0
    duration_rounds: int = 0
    per_client_jitter_rounds: int = 0
    update_ratio: float = 0.0

    def validate(self, *, enabled: bool) -> None:
        if not enabled:
            return
        if self.update_round < 0:
            raise ConfigError("update_detection.injection.update_round must be >= 0.")
        if self.duration_rounds < 0:
            raise ConfigError("update_detection.injection.duration_rounds must be >= 0.")
        if self.per_client_jitter_rounds < 0:
            raise ConfigError("update_detection.injection.per_client_jitter_rounds must be >= 0.")
        if self.update_ratio < 0.0 or self.update_ratio > 1.0:
            raise ConfigError("update_detection.injection.update_ratio must be in [0, 1].")


@dataclass
class UpdateDetectionTimeMappingConfig:
    base_date: str = ""
    round_duration_sec: int = 60

    def validate(self, *, enabled: bool) -> None:
        if not enabled:
            return
        if not self.base_date:
            raise ConfigError("update_detection.time_mapping.base_date must be set when update_detection.enabled=true.")
        try:
            dt.date.fromisoformat(self.base_date)
        except ValueError as exc:
            raise ConfigError(
                "update_detection.time_mapping.base_date must be an ISO date (YYYY-MM-DD)."
            ) from exc
        if self.round_duration_sec <= 0:
            raise ConfigError("update_detection.time_mapping.round_duration_sec must be > 0.")


@dataclass
class UpdateDetectionGptLookupConfig:
    enabled: bool = False
    window_days: int = 7
    threshold_ratio: float = 0.30
    window_rounds: int = 5
    aggregation: str = "rolling_avg"
    trusted_sources: Dict[str, List[str]] = field(default_factory=dict)

    def validate(self, *, enabled: bool) -> None:
        if not enabled:
            return
        if not isinstance(self.enabled, bool):
            raise ConfigError("update_detection.gpt_lookup.enabled must be a boolean.")
        if self.window_days <= 0:
            raise ConfigError("update_detection.gpt_lookup.window_days must be > 0.")
        if self.threshold_ratio <= 0 or self.threshold_ratio > 1:
            raise ConfigError("update_detection.gpt_lookup.threshold_ratio must be in (0, 1].")
        if self.window_rounds <= 0:
            raise ConfigError("update_detection.gpt_lookup.window_rounds must be > 0.")
        if self.aggregation not in ("rolling_avg",):
            raise ConfigError("update_detection.gpt_lookup.aggregation must be 'rolling_avg'.")
        if not isinstance(self.trusted_sources, dict):
            raise ConfigError("update_detection.gpt_lookup.trusted_sources must be a mapping.")
        for key, value in self.trusted_sources.items():
            if not key:
                raise ConfigError("update_detection.gpt_lookup.trusted_sources keys must be non-empty strings.")
            if not isinstance(value, list) or not all(isinstance(url, str) and url for url in value):
                raise ConfigError(
                    "update_detection.gpt_lookup.trusted_sources values must be lists of non-empty strings."
                )


@dataclass
class UpdateDetectionVendorInfo:
    vendor: str
    update_date: str

    def validate(self) -> None:
        if not self.vendor:
            raise ConfigError("update_detection.vendor_map entries must include a non-empty vendor.")
        if not self.update_date:
            raise ConfigError("update_detection.vendor_map entries must include update_date.")
        try:
            dt.datetime.fromisoformat(self.update_date)
        except ValueError as exc:
            raise ConfigError(
                "update_detection.vendor_map.update_date must be ISO date or datetime "
                "(YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS[+HH:MM])."
            ) from exc


@dataclass
class UpdateDetectionConfig:
    enabled: bool = False
    rounds: int = 50
    batches_per_round: int = 20
    batch_size: Optional[int] = None
    threshold_variant: str = "balanced"
    use_best_model: bool = True
    stop_policy: str = "continue_remaining"  # continue_remaining | stop_on_first_finished
    min_active_clients: Optional[int] = None
    min_anomaly_rate: float = 0.0
    loop_if_exhausted: bool = False
    detection_only: UpdateDetectionDetectionOnlyConfig = field(default_factory=UpdateDetectionDetectionOnlyConfig)
    data: UpdateDetectionDataConfig = field(default_factory=UpdateDetectionDataConfig)
    injection: UpdateDetectionInjectionConfig = field(default_factory=UpdateDetectionInjectionConfig)
    time_mapping: UpdateDetectionTimeMappingConfig = field(default_factory=UpdateDetectionTimeMappingConfig)
    gpt_lookup: UpdateDetectionGptLookupConfig = field(default_factory=UpdateDetectionGptLookupConfig)
    vendor_map: Dict[int, UpdateDetectionVendorInfo] = field(default_factory=dict)

    def validate(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigError("update_detection.enabled must be a boolean.")
        if not self.enabled:
            return
        if self.rounds <= 0:
            raise ConfigError("update_detection.rounds must be > 0.")
        if self.batches_per_round <= 0:
            raise ConfigError("update_detection.batches_per_round must be > 0.")
        if self.batch_size is not None and self.batch_size <= 0:
            raise ConfigError("update_detection.batch_size must be > 0 when set.")
        if not self.threshold_variant:
            raise ConfigError("update_detection.threshold_variant must be set.")
        if self.stop_policy not in ("continue_remaining", "stop_on_first_finished"):
            raise ConfigError("update_detection.stop_policy must be 'continue_remaining' or 'stop_on_first_finished'.")
        if self.min_active_clients is not None and self.min_active_clients <= 0:
            raise ConfigError("update_detection.min_active_clients must be > 0 when set.")
        if self.min_anomaly_rate < 0.0 or self.min_anomaly_rate > 1.0:
            raise ConfigError("update_detection.min_anomaly_rate must be in [0, 1].")
        if not isinstance(self.loop_if_exhausted, bool):
            raise ConfigError("update_detection.loop_if_exhausted must be a boolean.")
        if self.detection_only.enabled and not self.enabled:
            raise ConfigError("update_detection.detection_only.enabled requires update_detection.enabled=true.")
        self.detection_only.validate()
        self.data.validate(enabled=True)
        self.injection.validate(enabled=True)
        self.time_mapping.validate(enabled=True)
        self.gpt_lookup.validate(enabled=self.gpt_lookup.enabled)
        for vendor_info in self.vendor_map.values():
            vendor_info.validate()


@dataclass
class ExperimentConfig:
    name: str
    seed: int
    output_root: Path
    synthetic_fallback: bool = True
    runtime_analysis: bool = True

    data: DataConfig = field(default_factory=DataConfig)
    clients: ClientsConfig = field(default_factory=ClientsConfig)
    fl: FLConfig = field(default_factory=FLConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    orchestration: OrchestrationConfig = field(default_factory=OrchestrationConfig)
    artifacts: ArtifactsConfig = field(default_factory=ArtifactsConfig)
    synthetic_data: SyntheticDataConfig = field(default_factory=SyntheticDataConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    comparison: ComparisonConfig = field(default_factory=ComparisonConfig)
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    update_detection: UpdateDetectionConfig = field(default_factory=UpdateDetectionConfig)

    config_path: Optional[Path] = None  # populated on load

    def validate(self) -> None:
        if not self.name:
            raise ConfigError("experiment.name must be set.")
        if self.seed is None:
            raise ConfigError("experiment.seed must be set.")
        if self.seed < 0:
            warnings.warn(f"experiment.seed is negative ({self.seed}); consider a non-negative seed.")
        if not isinstance(self.runtime_analysis, bool):
            raise ConfigError("experiment.runtime_analysis must be a boolean.")
        self.data.validate()
        self.clients.validate()
        self.fl.validate()
        self.model.validate()
        self.orchestration.validate()
        self.artifacts.validate()
        self.synthetic_data.validate()
        self.anomaly.validate()
        self.comparison.validate()
        self.early_stopping.validate()
        self.update_detection.validate()

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _resolve_path(base_dir: Path, maybe_path: Any) -> Path:
    if maybe_path is None:
        raise ConfigError("Received None where a path was expected.")
    path = Path(maybe_path)
    if not path.is_absolute():
        path = base_dir / path
    return path


def _resolve_optional_path(base_dir: Path, maybe_path: Any) -> Optional[Path]:
    if maybe_path is None:
        return None
    return _resolve_path(base_dir, maybe_path)


def _optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    return float(value)


def load_config(config_path: Path) -> ExperimentConfig:
    """Load and validate configuration from a YAML file."""
    config_path = Path(config_path).expanduser().resolve()
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")
    with config_path.open("r") as f:
        raw = yaml.safe_load(f)
    if raw is None:
        raise ConfigError(f"Config file {config_path} is empty.")
    if not isinstance(raw, dict):
        raise ConfigError(f"Config file {config_path} must contain a YAML mapping at the top level.")

    base_dir = config_path.parent
    exp_raw = raw.get("experiment", {})
    data_raw = raw.get("data", {})
    clients_raw = raw.get("clients", {})
    fl_raw = raw.get("fl", {})
    model_raw = raw.get("model", {})
    orchestration_raw = raw.get("orchestration", {})
    artifacts_raw = raw.get("artifacts", {})
    synthetic_raw = raw.get("synthetic_data", {})
    anomaly_raw = raw.get("anomaly", {})
    comparison_raw = raw.get("comparison", {})
    early_stopping_raw = raw.get("early_stopping", {})
    update_raw = raw.get("update_detection", {}) or {}

    try:
        data_cfg = DataConfig(
            train_dir=_resolve_path(base_dir, data_raw["train_dir"]),
            train_pattern=data_raw.get("train_pattern", ""),
            global_test_dir=_resolve_path(base_dir, data_raw["global_test_dir"]) if data_raw.get("global_test_dir") else None,
            global_test_pattern=data_raw.get("global_test_pattern"),
            label_column=data_raw.get("label_column", ""),
            feature_columns=data_raw.get("feature_columns", []) or [],
            shuffle=bool(data_raw.get("shuffle", True)),
            split_seed=int(data_raw.get("split_seed", 123)),
            loader=data_raw.get("loader", "pandas"),
            stage_family_tests=bool(data_raw.get("stage_family_tests", False)),
        )
    except KeyError as exc:
        raise ConfigError(f"Missing required data config field: {exc}") from exc

    poison_cfg = PoisonConfig(**clients_raw.get("poison", {}))
    clients_cfg = ClientsConfig(
        num_clients=int(clients_raw.get("num_clients", 0)),
        devices_per_client=clients_raw.get("devices_per_client", "even_round_robin"),
        poison=poison_cfg,
    )

    fl_cfg = FLConfig(
        algorithm=fl_raw.get("algorithm", "fedavg"),
        rounds=int(fl_raw.get("rounds", 5)),
        local_epochs=int(fl_raw.get("local_epochs", 1)),
        batch_size=int(fl_raw.get("batch_size", 64)),
        lr=float(fl_raw.get("lr", 0.001)),
        optimizer=fl_raw.get("optimizer", "sgd"),
        optimizer_params=fl_raw.get("optimizer_params", {}) or {},
        scheduler=fl_raw.get("scheduler", {}) or {},
        grad_clip_norm=fl_raw.get("grad_clip_norm", None),
        proximal_mu=float(fl_raw.get("proximal_mu", 0.0)),
        server_optimizer=fl_raw.get("server_optimizer", {}) or {},
    )

    try:
        model_cfg = ModelConfig(
            input_dim=int(model_raw["input_dim"]),
            ae_hidden_dims=model_raw.get("ae_hidden_dims", [256, 128]),
            ae_latent_dim=int(model_raw.get("ae_latent_dim", 64)),
            ae_dropout=float(model_raw.get("ae_dropout", 0.2)),
        )
    except KeyError as exc:
        raise ConfigError(f"Missing required model config field: {exc}") from exc


    try:
        orchestration_cfg = OrchestrationConfig(
            server_port=int(orchestration_raw.get("server_port", 8080)),
            resources=orchestration_raw.get("resources", {"cpu": "1.0", "gpu": None}) or {},
            timeout_per_round_sec=int(orchestration_raw.get("timeout_per_round_sec", 600)),
        )
    except KeyError as exc:
        raise ConfigError(f"Missing required orchestration config field: {exc}") from exc

    artifacts_cfg = ArtifactsConfig(
        save_global_every=int(artifacts_raw.get("save_global_every", 1)),
        save_clients_every=artifacts_raw.get("save_clients_every", None),
    )

    synthetic_cfg = SyntheticDataConfig(
        enabled=bool(synthetic_raw.get("enabled", True)),
        num_devices=int(synthetic_raw.get("num_devices", 4)),
        samples_per_device=int(synthetic_raw.get("samples_per_device", 500)),
        num_features=int(synthetic_raw.get("num_features", 128)),
        class_balance=float(synthetic_raw.get("class_balance", 0.5)),
    )

    anomaly_cfg = AnomalyConfig(
        enabled=bool(anomaly_raw.get("enabled", True)),
        label_mode=anomaly_raw.get("label_mode", "contains"),
        val_ratio=float(anomaly_raw.get("val_ratio", 0.1)),
        stratify_val_split=bool(anomaly_raw.get("stratify_val_split", False)),
        augment_val_from_test=bool(anomaly_raw.get("augment_val_from_test", False)),
        augment_val_fraction=float(anomaly_raw.get("augment_val_fraction", 0.1)),
        target_fpr=float(anomaly_raw.get("target_fpr", 0.01)),
        threshold_from_global_test=bool(anomaly_raw.get("threshold_from_global_test", False)),
        threshold_split_ratio=float(anomaly_raw.get("threshold_split_ratio", 0.0)),
        threshold_split_per_device=bool(anomaly_raw.get("threshold_split_per_device", False)),
        label_binarize_cutoff=float(anomaly_raw.get("label_binarize_cutoff", 0.0)),
        columns_to_drop=anomaly_raw.get("columns_to_drop", ["deviceid"]) or [],
    )

    comparison_cfg = ComparisonConfig(
        enabled=bool(comparison_raw.get("enabled", True)),
        baseline_dir=_resolve_path(base_dir, comparison_raw.get("baseline_dir", "./tmp")),
        baseline_slice_key=comparison_raw.get("baseline_slice_key", "all"),
        baseline_scenario=comparison_raw.get("baseline_scenario", "balanced"),
        threshold_variant=comparison_raw.get("threshold_variant", "balanced"),
        per_family_eval=bool(comparison_raw.get("per_family_eval", False)),
        use_family_thresholds=bool(comparison_raw.get("use_family_thresholds", False)),
    )

    early_stopping_cfg = EarlyStoppingConfig(
        enabled=bool(early_stopping_raw.get("enabled", True)),
        track_best_if_disabled=bool(early_stopping_raw.get("track_best_if_disabled", True)),
        monitor=early_stopping_raw.get("monitor", "auroc"),
        mode=early_stopping_raw.get("mode", "max"),
        min_delta=float(early_stopping_raw.get("min_delta", 0.001)),
        patience=int(early_stopping_raw.get("patience", 5)),
        min_rounds=int(early_stopping_raw.get("min_rounds", 10)),
        restore_best=bool(early_stopping_raw.get("restore_best", True)),
    )

    detection_only_raw = update_raw.get("detection_only", {}) or {}
    update_data_raw = update_raw.get("data", {}) or {}
    injection_raw = update_raw.get("injection", {}) or {}
    time_mapping_raw = update_raw.get("time_mapping", {}) or {}
    gpt_raw = update_raw.get("gpt_lookup", {}) or {}
    vendor_map_raw = update_raw.get("vendor_map", {}) or {}

    detection_only_cfg = UpdateDetectionDetectionOnlyConfig(
        enabled=bool(detection_only_raw.get("enabled", False)),
        model_path=_resolve_optional_path(base_dir, detection_only_raw.get("model_path")),
        metrics_path=_resolve_optional_path(base_dir, detection_only_raw.get("metrics_path")),
        threshold_override=_optional_float(detection_only_raw.get("threshold_override")),
    )

    update_data_cfg = UpdateDetectionDataConfig(
        normal_dir=_resolve_optional_path(base_dir, update_data_raw.get("normal_dir")),
        normal_pattern=update_data_raw.get("normal_pattern", ""),
        update_dir=_resolve_optional_path(base_dir, update_data_raw.get("update_dir")),
        update_pattern=update_data_raw.get("update_pattern", ""),
        label_column=update_data_raw.get("label_column") or data_cfg.label_column,
        loader=update_data_raw.get("loader") or data_cfg.loader,
    )

    injection_cfg = UpdateDetectionInjectionConfig(
        update_round=int(injection_raw.get("update_round", 0)),
        duration_rounds=int(injection_raw.get("duration_rounds", 0)),
        per_client_jitter_rounds=int(injection_raw.get("per_client_jitter_rounds", 0)),
        update_ratio=float(injection_raw.get("update_ratio", 0.0)),
    )

    time_mapping_cfg = UpdateDetectionTimeMappingConfig(
        base_date=time_mapping_raw.get("base_date", ""),
        round_duration_sec=int(time_mapping_raw.get("round_duration_sec", 60)),
    )

    gpt_trusted_raw = gpt_raw.get("trusted_sources", {}) or {}
    trusted_sources: Dict[str, List[str]] = {}
    if isinstance(gpt_trusted_raw, dict):
        for key, value in gpt_trusted_raw.items():
            if value is None:
                continue
            if not isinstance(value, list):
                raise ConfigError("update_detection.gpt_lookup.trusted_sources values must be lists.")
            trusted_sources[str(key)] = [str(item) for item in value if item]
    elif gpt_trusted_raw:
        raise ConfigError("update_detection.gpt_lookup.trusted_sources must be a mapping.")

    gpt_cfg = UpdateDetectionGptLookupConfig(
        enabled=bool(gpt_raw.get("enabled", False)),
        window_days=int(gpt_raw.get("window_days", 7)),
        threshold_ratio=float(gpt_raw.get("threshold_ratio", 0.30)),
        window_rounds=int(gpt_raw.get("window_rounds", 5)),
        aggregation=str(gpt_raw.get("aggregation", "rolling_avg")),
        trusted_sources=trusted_sources,
    )

    vendor_map: Dict[int, UpdateDetectionVendorInfo] = {}
    if isinstance(vendor_map_raw, dict):
        for key, value in vendor_map_raw.items():
            try:
                device_id = int(key)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"update_detection.vendor_map key '{key}' is not a valid integer device id.") from exc
            if not isinstance(value, dict):
                raise ConfigError("update_detection.vendor_map entries must be mappings with vendor/update_date.")
            vendor_map[device_id] = UpdateDetectionVendorInfo(
                vendor=str(value.get("vendor", "")),
                update_date=str(value.get("update_date", "")),
            )
    elif vendor_map_raw:
        raise ConfigError("update_detection.vendor_map must be a mapping of device_id -> {vendor, update_date}.")

    update_detection_cfg = UpdateDetectionConfig(
        enabled=bool(update_raw.get("enabled", False)),
        rounds=int(update_raw.get("rounds", 50)),
        batches_per_round=int(update_raw.get("batches_per_round", 20)),
        batch_size=int(update_raw["batch_size"]) if update_raw.get("batch_size") is not None else None,
        threshold_variant=update_raw.get("threshold_variant", "balanced"),
        use_best_model=bool(update_raw.get("use_best_model", True)),
        stop_policy=update_raw.get("stop_policy", "continue_remaining"),
        min_active_clients=int(update_raw["min_active_clients"]) if update_raw.get("min_active_clients") is not None else None,
        min_anomaly_rate=float(update_raw.get("min_anomaly_rate", 0.0)),
        loop_if_exhausted=bool(update_raw.get("loop_if_exhausted", False)),
        detection_only=detection_only_cfg,
        data=update_data_cfg,
        injection=injection_cfg,
        time_mapping=time_mapping_cfg,
        gpt_lookup=gpt_cfg,
        vendor_map=vendor_map,
    )

    exp_cfg = ExperimentConfig(
        name=exp_raw.get("name", ""),
        seed=int(exp_raw.get("seed", 0)),
        output_root=_resolve_path(base_dir, exp_raw.get("output_root", "./runs")),
        synthetic_fallback=bool(exp_raw.get("synthetic_fallback", True)),
        runtime_analysis=bool(exp_raw.get("runtime_analysis", True)),
        data=data_cfg,
        clients=clients_cfg,
        fl=fl_cfg,
        model=model_cfg,
        orchestration=orchestration_cfg,
        artifacts=artifacts_cfg,
        synthetic_data=synthetic_cfg,
        anomaly=anomaly_cfg,
        comparison=comparison_cfg,
        early_stopping=early_stopping_cfg,
        update_detection=update_detection_cfg,
        config_path=config_path,
    )

    exp_cfg.validate()
    return exp_cfg
