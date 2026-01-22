#!/bin/bash
# Fix PySR installation issues

echo "🔧 Fixing PySR Julia Backend Setup"
echo "===================================="

# Activate virtual environment
source venv/bin/activate

# Step 1: Fix SSL certificates for Python 3.14
echo ""
echo "Step 1: Fixing SSL certificates..."
# Install certificates using the certifi package
pip install --upgrade certifi

# Configure environment to use the existing Julia installation
echo ""
echo "Step 2: Configuring Julia path..."
export JULIA_DEPOT_PATH="$HOME/.julia"
export PYTHON_JULIAPKG_OFFLINE=yes  # Use offline mode
export PYTHON_JULIACALL_BINDIR="/opt/homebrew/bin"  # Point to Homebrew Julia

# Alternative: Install Julia 1.10 via juliaup (recommended)
echo ""
echo "Step 3: Installing juliaup (Julia version manager)..."
echo "This will allow us to install the correct Julia version."

curl -fsSL https://install.julialang.org | sh -s -- --yes --default-channel 1.10

# Add juliaup to PATH for this session
export PATH="$HOME/.juliaup/bin:$PATH"

echo ""
echo "Step 4: Installing Julia 1.10..."
juliaup add 1.10
juliaup default 1.10

echo ""
echo "Step 5: Verifying Julia installation..."
julia --version

echo ""
echo "Step 6: Installing PySR Julia backend..."
python -c "import pysr; pysr.install()"

echo ""
echo "✅ Setup complete!"
echo ""
echo "Test it with: python -c 'from pysr import PySRRegressor; print(\"PySR works!\")'"
