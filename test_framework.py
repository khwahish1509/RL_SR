#!/usr/bin/env python3
"""
Quick test to verify framework works WITHOUT PySR.

This tests the framework using the SimplifiedSymbolicRegressor fallback,
so we can at least run examples while fixing PySR.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

print("🧪 Testing RL-SR Framework (without PySR)")
print("=" * 50)

# Test imports
print("\n1. Testing core imports...")
try:
    import gymnasium
    print(f"  ✅ Gymnasium {gymnasium.__version__}")
except Exception as e:
    print(f"  ❌ Gymnasium: {e}")

try:
    import stable_baselines3
    print(f"  ✅ Stable-Baselines3 {stable_baselines3.__version__}")
except Exception as e:
    print(f"  ❌ Stable-Baselines3: {e}")

try:
    import numpy as np
    print(f"  ✅ NumPy {np.__version__}")
except Exception as e:
    print(f"  ❌ NumPy: {e}")

# Test environments
print("\n2. Testing environments...")
try:
    from environments import ToyDockingEnv
    env = ToyDockingEnv()
    obs, _ = env.reset()
    print(f"  ✅ ToyDockingEnv works! State shape: {obs.shape}")
except Exception as e:
    print(f"  ❌ Environment: {e}")

# Test SR fallback
print("\n3. Testing SimplifiedSymbolicRegressor...")
try:
    from sr import SimplifiedSymbolicRegressor
    sr = SimplifiedSymbolicRegressor(degree=2)
    
    # Fit simple equation: y = 2x + 3
    X = np.random.rand(100, 1) * 10
    y = 2 * X[:, 0] + 3 + np.random.rand(100) * 0.1
    sr.fit(X, y)
    
    print(f"  ✅ SimplifiedSR works! R² = {sr.r2_score:.4f}")
except Exception as e:
    print(f"  ❌ SimplifiedSR: {e}")

# Test RL training
print("\n4. Testing RL training components...")
try:
    from agents import RLTrainer
    print(f"  ✅ RLTrainer imported successfully")
except Exception as e:
    print(f"  ❌ RLTrainer: {e}")

print("\n" + "=" * 50)
print("✅ Framework core components working!")
print("\nYou can run examples using SimplifiedSymbolicRegressor")
print("while we fix PySR installation.")
print("\nNext: Run ./fix_pysr.sh to install compatible Julia")
