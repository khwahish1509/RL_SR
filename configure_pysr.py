#!/usr/bin/env python3
"""
Configure PySR to use locally installed Julia 1.10 from juliaup.
This bypasses SSL issues by using existing Julia installation.
"""

import os
import json
from pathlib import Path

# Set environment variables to use juliaup's Julia
os.environ['PYTHON_JULIACALL_BINDIR'] = str(Path.home() / '.juliaup' / 'bin')
os.environ['PYTHON_JULIAPKG_OFFLINE'] = 'yes'  # Don't try to download Julia

# Create juliapkg config to use local Julia
venv_path = Path(__file__).parent / 'venv'
juliapkg_dir = venv_path / 'lib' / 'python3.14' / 'site-packages' / 'juliapkg'

# Update juliapkg to use local Julia  
config = {
    "julia": "~/.juliaup/bin/julia",
    "version": "1.10"
}

print("🔧 Configuring PySR to use Julia 1.10 from juliaup...")
print(f"   Julia path: {Path.home() / '.juliaup' / 'bin' / 'julia'}")

# Test Julia
import subprocess
result = subprocess.run(
    [str(Path.home() / '.juliaup' / 'bin' / 'julia'), '--version'],
    capture_output=True,
    text=True
)
print(f"   Julia version: {result.stdout.strip()}")

# Now try to import juliacall with proper configuration
print("\n🧪 Testing PySR import...")
try:
    from juliacall import Main as jl
    print("   ✅ juliacall imported successfully!")
    
    # Test basic Julia expression
    result = jl.seval("2 + 2")
    print(f"   ✅ Julia execution works: 2 + 2 = {result}")
    
    # Now install PySR packages
    print("\n📦 Installing PySR Julia packages...")
    import pysr
    pysr.install()
    
    print("\n🎉 PySR configured successfully!")
    
except Exception as e:
    print(f"   ❌ Error: {e}")
    print("\n💡 Fallback: SimplifiedSymbolicRegressor will be used")
