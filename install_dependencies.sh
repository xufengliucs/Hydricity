#!/bin/bash

# Installation script for hydricity project dependencies

echo "Installing hydricity project dependencies..."

# Install PyTorch (CPU version)
echo "Installing PyTorch..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install core dependencies
echo "Installing core dependencies..."
pip install torch-geometric pytorch-lightning torchmetrics hydra-core pandas numpy matplotlib seaborn scikit-learn pytest

echo "Installing Equiformer dependencies..."
pip install e3nn torch-scatter

echo "Installation completed!"
echo ""
echo "To test with QM9 dataset:"
echo "python scripts/train.py +experiment=schnet_qm9"
echo ""
echo "To test with hydricity data:"
echo "python scripts/train.py +experiment=schnet_hydricity"
