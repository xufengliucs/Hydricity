from dataclasses import dataclass, field
from typing import List, Optional


DEFAULT_MODEL_TYPE = "schnet"
DEFAULT_HIDDEN_CHANNELS = 128
DEFAULT_NUM_FILTERS = 128
DEFAULT_NUM_INTERACTIONS = 6
DEFAULT_NUM_GAUSSIANS = 50
DEFAULT_CUTOFF = 10.0
DEFAULT_FUSION = "concat"
DEFAULT_NUM_HEADS = 4
DEFAULT_MULTITASK = False
DEFAULT_NUM_BLOCKS = 6
DEFAULT_NUM_BILINEAR = 8
DEFAULT_NUM_SPHERICAL = 7
DEFAULT_NUM_RADIAL = 6
DEFAULT_IRREPS_IN = "5x0e"
DEFAULT_IRREPS_OUT = "16x0e + 8x1e + 4x2e"
DEFAULT_IRREPS_NODE_ATTR = "5x0e"
DEFAULT_MAX_RADIUS = 5.0
DEFAULT_NUMBER_OF_BASIS = 128
DEFAULT_RADIAL_LAYERS = 1
DEFAULT_RADIAL_NEURONS = 64
DEFAULT_NUM_NEIGHBORS = 40.0
DEFAULT_NUM_NODES = 100.0
DEFAULT_EQUIFORMER_NUM_LAYERS = 3

DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 0.0

DEFAULT_SCHEDULER_FACTOR = 0.5
DEFAULT_SCHEDULER_PATIENCE = 10
DEFAULT_MIN_LR = 1e-6

DEFAULT_TARGET_METHOD = "wB97MV"
DEFAULT_BASE_METHOD = "Freq"
DEFAULT_TASK_TYPE = "hydricity"
DEFAULT_DATASET_TYPE = "hydricity"
DEFAULT_NORMALIZE_TARGETS = False
DEFAULT_BATCH_SIZE = 32
DEFAULT_NUM_WORKERS = 4
DEFAULT_TRAIN_SPLIT = 0.8
DEFAULT_VAL_SPLIT = 0.1
DEFAULT_SEED = 42

DEFAULT_MAX_EPOCHS = 100
DEFAULT_ACCELERATOR = "auto"
DEFAULT_DEVICES = 1
DEFAULT_STRATEGY = "auto"
DEFAULT_LOGGER = "wandb"
DEFAULT_LOG_EVERY_N_STEPS = 10

DEFAULT_EXPERIMENT_NAME = "hydricity_experiment"


@dataclass
class ModelConfig:
    type: str = DEFAULT_MODEL_TYPE
    hidden_channels: int = DEFAULT_HIDDEN_CHANNELS
    num_filters: int = DEFAULT_NUM_FILTERS
    num_interactions: int = DEFAULT_NUM_INTERACTIONS
    num_gaussians: int = DEFAULT_NUM_GAUSSIANS
    cutoff: float = DEFAULT_CUTOFF
    fusion: str = DEFAULT_FUSION
    num_heads: int = DEFAULT_NUM_HEADS
    multitask: bool = DEFAULT_MULTITASK
    num_blocks: int = DEFAULT_NUM_BLOCKS
    num_bilinear: int = DEFAULT_NUM_BILINEAR
    num_spherical: int = DEFAULT_NUM_SPHERICAL
    num_radial: int = DEFAULT_NUM_RADIAL
    irreps_in: str = DEFAULT_IRREPS_IN
    irreps_out: str = DEFAULT_IRREPS_OUT
    irreps_node_attr: str = DEFAULT_IRREPS_NODE_ATTR
    max_radius: float = DEFAULT_MAX_RADIUS
    number_of_basis: int = DEFAULT_NUMBER_OF_BASIS
    radial_layers: int = DEFAULT_RADIAL_LAYERS
    radial_neurons: int = DEFAULT_RADIAL_NEURONS
    num_neighbors: float = DEFAULT_NUM_NEIGHBORS
    num_nodes: float = DEFAULT_NUM_NODES
    equiformer_num_layers: int = DEFAULT_EQUIFORMER_NUM_LAYERS


@dataclass
class OptimizerConfig:
    lr: float = DEFAULT_LR
    weight_decay: float = DEFAULT_WEIGHT_DECAY


@dataclass
class SchedulerConfig:
    factor: float = DEFAULT_SCHEDULER_FACTOR
    patience: int = DEFAULT_SCHEDULER_PATIENCE
    min_lr: float = DEFAULT_MIN_LR


@dataclass
class DataConfig:
    data_paths: List[str] = field(default_factory=list)
    dataset_type: str = DEFAULT_DATASET_TYPE
    target_method: str = DEFAULT_TARGET_METHOD
    base_method: Optional[str] = DEFAULT_BASE_METHOD
    task_type: str = DEFAULT_TASK_TYPE
    normalize_targets: bool = DEFAULT_NORMALIZE_TARGETS
    batch_size: int = DEFAULT_BATCH_SIZE
    num_workers: int = DEFAULT_NUM_WORKERS
    train_split: float = DEFAULT_TRAIN_SPLIT
    val_split: float = DEFAULT_VAL_SPLIT
    seed: int = DEFAULT_SEED
    qm9_root: Optional[str] = None
    target: str = "mu"


@dataclass
class TrainerConfig:
    max_epochs: int = DEFAULT_MAX_EPOCHS
    accelerator: str = DEFAULT_ACCELERATOR
    devices: int = DEFAULT_DEVICES
    strategy: str = DEFAULT_STRATEGY
    logger: str = DEFAULT_LOGGER
    log_every_n_steps: int = DEFAULT_LOG_EVERY_N_STEPS


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    name: str = DEFAULT_EXPERIMENT_NAME


def register_configs():
    """Register structured configs with OmegaConf for Hydra."""
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("eval", eval)


def get_default_config() -> ExperimentConfig:
    """Get default experiment configuration using all DEFAULT_* constants."""
    return ExperimentConfig()
