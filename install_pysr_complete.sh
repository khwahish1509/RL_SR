#!/bin/bash
# Complete PySR setup script with Julia 1.10

set -e

echo "🚀 Setting up PySR with Julia 1.10"
echo "=" * 60

# Activate venv
source venv/bin/activate

# Put juliaup Julia FIRST in PATH (before Homebrew)
export PATH="$HOME/.juliaup/bin:$PATH"

# Verify Julia 1.10
echo "✓ Julia version:"
julia --version

# Set environment variables for juliacall
export PYTHON_JULIACALL_BINDIR="$HOME/.juliaup/bin"
export JULIA_BINDIR="$HOME/.juliaup/bin"

echo -e "\n📦 Installing PySR Julia packages..."

# Create Python script to install
cat > /tmp/install_pysr.py << 'EOF'
import os
import sys

# Ensure PATH has juliaup first
julia_bin = os.path.expanduser('~/.juliaup/bin')
os.environ['PATH'] = julia_bin + ':' + os.environ.get('PATH', '')
os.environ['PYTHON_JULIACALL_BINDIR'] = julia_bin
os.environ['JULIA_BINDIR'] = julia_bin

print("🔧 Configuring juliacall to use Julia 1.10...")

# Import juliacall - it should now find Julia 1.10
try:
    from juliacall import Main as jl
    print(f"✅ Julia loaded: {jl.VERSION}")
    
    # Install SymbolicRegression.jl package
    print("\n📦 Installing SymbolicRegression.jl...")
    jl.seval('import Pkg')
    jl.seval('Pkg.add("SymbolicRegression")')
    
    print("\n🧪 Testing PySR...")
    from pysr import PySRRegressor
    import numpy as np
    
    # Quick test
    X = np.random.randn(50, 2)
    y = 2*X[:, 0] + 3*X[:, 1]
    
    model = PySRRegressor(
        niterations=2,
        binary_operators=["+", "*"],
        populations=2,
        verbosity=0
    )
    print("   Training test model...")
    model.fit(X, y)
    
    print("\n🎉 PySR FULLY WORKING!")
    print(f"   Test equation discovered")
    print("\n✅ Symbolic regression enabled!")
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
EOF

# Run the installation
python3 /tmp/install_pysr.py

echo -e "\n=" * 60
echo "✅ Setup complete! PySR ready to use."
echo ""
echo "To use PySR, always activate venv and set PATH:"
echo "  source venv/bin/activate"
echo "  export PATH=\"\$HOME/.juliaup/bin:\$PATH\""
