# PySR Environment Configuration
# Source this before using PySR

export PATH="$HOME/.juliaup/bin:$PATH"
export PYTHON_JULIACALL_BINDIR="$HOME/.juliaup/bin"
export JULIA_BINDIR="$HOME/.juliaup/bin"

# Activate virtual environment
source "$(dirname "${BASH_SOURCE[0]}")/venv/bin/activate"

echo "✅ PySR environment ready (Julia 1.10.10)"
