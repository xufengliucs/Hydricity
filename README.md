# Hydricity

A modular framework for predicting hydricity using graph neural networks.

## Features

- **Modular Design**: Separate modules for data, models, training, and utilities
- **PyTorch Lightning**: Multi-GPU training with automatic logging
- **Hydra Configuration**: Flexible parameter management via YAML
- **Testing**: Focused smoke and unit tests with pytest
- **Analysis**: Small scripts for tabular summaries and plots
- **Extensible**: Easy to add new models and datasets

## Installation

```bash
pip install -e .
```

For PyTorch Geometric and Equiformer dependencies, use the provided installation
script or install versions that match your CUDA/PyTorch environment:

```bash
./install_dependencies.sh
```

## Quick Start

### 1. Data Analysis

```bash
python scripts/analyze.py
```

### 2. Training

```bash
python scripts/train.py +experiment=schnet_hydricity
```

Delta hydricity training with the local-center SchNet variant:

```bash
export HYDRICITY_DATA_ROOT=/path/to/processed/data
python scripts/train.py +experiment=schnet_delta_hydricity
```

Hybrid split experiments:

```bash
python scripts/train.py +experiment=schnet_delta_hybrid
```

The hybrid config defaults to size-based mixing. You can switch strategies from
the command line:

```bash
python scripts/train.py +experiment=schnet_delta_hybrid data.split_strategy=scaffold data.primary_fraction=0.6 data.mix_ratio=0.03
python scripts/train.py +experiment=schnet_delta_hybrid data.split_strategy=sample data.mix_ratio=0.10
```

### 3. Custom Configuration

Edit `configs/experiment/schnet_hydricity.yaml` and run:

```bash
python scripts/train.py +experiment=schnet_hydricity model.hidden_channels=256
```

## Project Structure

```
hydricity/
├── src/hydricity/
│   ├── data/          # Data loading and PyTorch datasets
│   ├── models/        # GNN model architectures
│   ├── train/         # Lightning modules and training logic
│   ├── utils/         # Experiment and plotting helpers
│   └── config/        # Configuration schemas
├── tests/             # Unit tests
├── scripts/           # Command-line entry points
├── configs/           # Hydra configuration files
├── setup.py           # Package installation
└── requirements.txt   # Dependencies
```

Large datasets are not tracked in the repository. By default, the project looks
for QM9 data under `data/qm9`; set `HYDRICITY_QM9_ROOT` to use another location.
Hydricity pickle inputs can be configured through `HYDRICITY_DATA_ROOT` or
overridden directly in the Hydra config.

## Configuration

The project uses Hydra for configuration management. Key configuration files:

- `configs/experiment/schnet_hydricity.yaml`: Main experiment config
- `configs/analysis.yaml`: Data analysis config

You can override any parameter from command line:

```bash
python scripts/train.py trainer.max_epochs=50 data.batch_size=64
```

## Models

Currently supported models:
- **SchNet**: Standard SchNet for molecular property prediction
- **DimeNet++**: More advanced GNN with directional message passing
- **Equiformer**: E(3)-equivariant GNN for improved geometric representations

### Using Equiformer

Equiformer requires additional dependencies. Install them with:

```bash
pip install e3nn torch-scatter
```

Then use Equiformer in your configuration:

```yaml
model:
  type: "equiformer"
  irreps_in: "5x0e"
  irreps_out: "16x0e + 8x1e + 4x2e"
  max_radius: 5.0
  number_of_basis: 128
  equiformer_num_layers: 3
```

## Datasets

The project supports multiple datasets:
- **Hydricity**: Paired hydride/cation molecules for hydricity prediction
- **QM9**: Single molecule property prediction dataset

### Using QM9 Dataset

To use QM9 for testing SchNet or other models:

```bash
python scripts/train.py +experiment=schnet_qm9
```

The QM9 configuration includes:
- Target property selection (mu, alpha, homo, lumo, gap, etc.)
- Automatic data splitting
- Target normalization options

## Data Format

The project expects preprocessed data in pickle format containing:
- Molecular geometries (coordinates)
- Atomic numbers
- Computed properties (energies, dipoles, etc.)
- Hydricity values

## Testing

Run tests with:

```bash
pytest tests/
```

## Development

### Adding a New Model

1. Implement the model in `src/hydricity/models/`
2. Add it to the config schema in `src/hydricity/config/`
3. Update the Lightning module to handle the new model type

### Adding a New Dataset

1. Create a new dataset class in `src/hydricity/data/`
2. Update the data module to support the new dataset
3. Add configuration options

## License

MIT License
