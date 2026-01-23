#!/usr/bin/env python3
"""
Force PySR to use Julia 1.10 by directly configuring juliacall.
"""

import os
import sys

# Force Julia path before any imports
julia_path = os.path.expanduser('~/.juliaup/bin/julia')
os.environ['JULIA_BINDIR'] = os.path.expanduser('~/.juliaup/bin')
os.environ['PYTHON_JULIACALL_BINDIR'] = os.path.expanduser('~/.juliaup/bin')

print("🔧 Forcing PySR to use Julia 1.10...")
print(f"   Julia binary: {julia_path}")

# Verify Julia works
import subprocess
result = subprocess.run([julia_path, '--version'], capture_output=True, text=True)
print(f" {result.stdout.strip()}")

# Configure juliacall before importing it
os.environ['PYTHON_JULIACALL_HANDLE_SIGNALS'] = 'yes'
os.environ['PYTHON_JULIACALL_THREADS'] = 'auto'

print("\n📦 Installing PySR Julia packages...")

# Import and configure juliacall directly
from juliacall import Main as jl

# Test basic functionality
print("✅ Julia loaded successfully!")
print(f"   Test: 2+2 = {jl.seval('2+2')}")

# Now install PySR packages using Julia package manager
print("\n📦 Installing SymbolicRegression.jl...")
jl.seval('import Pkg')
jl.seval('Pkg.add("SymbolicRegression")')

print("\n🧪 Testing PySR...")
from pysr import PySRRegressor
import numpy as np

# Quick test
X = np.random.rand(100, 2)
y = 2.5*X[:, 0] + 3.7*X[:, 1] + np.random.rand(100)*0.1

print("   Training quick SR model...")
model = PySRRegressor(
    niterations=5,
    binary_operators=["+", "*"],
    unary_operators=[],
    population_size=10,
    verbosity=0
)
model.fit(X, y)

print(f"\n🎉 PySR WORKING!")
print(f"   Best equation: {model.get_best()[0 if hasattr(model.get_best(), '__iter__') else 'equation']}")
print(f"\n✅ Full symbolic regression now enabled!")
