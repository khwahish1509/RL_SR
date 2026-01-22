#!/bin/bash
# Setup script for RL-SR-IDP framework

echo "🔧 Setting up RL-SR-IDP Framework"
echo "=================================="

# Activate virtual environment
echo "✓ Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "✓ Upgrading pip..."
pip install --upgrade pip

# Install all dependencies
echo "✓ Installing dependencies from requirements.txt..."
pip install -r requirements.txt

# Install PySR Julia backend
echo "✓ Installing PySR Julia backend (this may take a few minutes)..."
python -c "import pysr; pysr.install()"

# Verify installation
echo ""
echo "🧪 Verifying installation..."
python -c "
import gymnasium
import stable_baselines3
from pysr import PySRRegressor
import numpy as np
print('✅ Gymnasium:', gymnasium.__version__)
print('✅ Stable-Baselines3:', stable_baselines3.__version__)
print('✅ PySR: installed')
print('✅ NumPy:', np.__version__)
print('')
print('🎉 All dependencies installed successfully!')
"

echo ""
echo "📝 Next steps:"
echo "  1. Activate venv: source venv/bin/activate"
echo "  2. Run test: python examples/toy_docking.py"
echo ""
