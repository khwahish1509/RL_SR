#!/usr/bin/env python3
"""
Split multi-model PDB file into individual conformer files.

Usage:
    python scripts/split_pdb_models.py data/raw/ped/ensemble/PED00006e001.pdb
"""

import sys
from pathlib import Path


def split_pdb_models(input_pdb: str, output_dir: str = None):
    """
    Split multi-model PDB file into individual files.
    
    Args:
        input_pdb: Path to multi-model PDB file
        output_dir: Directory to save individual models (default: same as input)
    """
    input_path = Path(input_pdb)
    
    if output_dir is None:
        output_dir = input_path.parent
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📂 Splitting {input_path.name}...")
    print(f"   Output directory: {output_dir}")
    
    current_model = []
    model_num = 0
    models_written = 0
    
    with open(input_path, 'r') as f:
        for line in f:
            if line.startswith("MODEL"):
                # Start new model
                current_model = [line]
                model_num = int(line.split()[1])
                
            elif line.startswith("ENDMDL"):
                # End current model
                current_model.append(line)
                
                # Write model to file
                output_file = output_dir / f"conformer_{model_num-1:03d}.pdb"
                with open(output_file, 'w') as out_f:
                    out_f.writelines(current_model)
                
                models_written += 1
                if models_written % 50 == 0:
                    print(f"   Wrote {models_written} models...")
                
                # Reset
                current_model = []
                
            else:
                # Add line to current model
                if current_model:  # Only if we're in a model
                    current_model.append(line)
    
    print(f"\n✅ Successfully split {models_written} models!")
    print(f"   Files: {output_dir}/conformer_000.pdb to conformer_{models_written-1:03d}.pdb")
    
    return models_written


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python split_pdb_models.py <input_pdb_file> [output_dir]")
        print("Example: python scripts/split_pdb_models.py data/raw/ped/ensemble/PED00006e001.pdb")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    
    split_pdb_models(input_file, output_dir)
