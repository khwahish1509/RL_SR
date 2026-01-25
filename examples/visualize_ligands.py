#!/usr/bin/env python3
"""
Demonstrate that SMILES strings are REALLY converted to 3D structures.
This script will:
1. Load ligand SMILES
2. Convert to 3D coordinates
3. Print the actual XYZ coordinates
4. Save as viewable files
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import json

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    RDKIT_AVAILABLE = True
except ImportError:
    print("❌ RDKit not available. Install with: pip install rdkit")
    sys.exit(1)


def smiles_to_3d(smiles, name="molecule"):
    """
    Convert SMILES string to 3D molecular structure.
    
    Returns the RDKit molecule object with 3D coordinates.
    """
    print(f"\n{'='*70}")
    print(f"Converting: {name}")
    print(f"{'='*70}")
    print(f"SMILES: {smiles}")
    
    # Step 1: Parse SMILES string
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print("❌ Invalid SMILES")
        return None
    
    print(f"✅ Parsed SMILES successfully")
    print(f"   Atoms: {mol.GetNumAtoms()}")
    print(f"   Bonds: {mol.GetNumBonds()}")
    
    # Step 2: Add hydrogen atoms (they're implicit in SMILES)
    mol = Chem.AddHs(mol)
    print(f"✅ Added hydrogens: {mol.GetNumAtoms()} total atoms")
    
    # Step 3: Generate 3D coordinates (THIS IS THE MAGIC!)
    print("\n🔄 Generating 3D structure...")
    result = AllChem.EmbedMolecule(mol, randomSeed=42)
    
    if result == -1:
        print("❌ Failed to generate 3D coordinates")
        return None
    
    print("✅ 3D coordinates generated!")
    
    # Step 4: Optimize geometry (minimize energy)
    print("🔄 Optimizing molecular geometry...")
    AllChem.UFFOptimizeMolecule(mol, maxIters=200)
    print("✅ Geometry optimized!")
    
    # Step 5: Extract and print actual 3D coordinates
    print("\n" + "="*70)
    print("ACTUAL 3D COORDINATES (Angstroms)")
    print("="*70)
    print(f"{'Atom':<6} {'Element':<8} {'X':>10} {'Y':>10} {'Z':>10}")
    print("-" * 70)
    
    conf = mol.GetConformer()
    coords = []
    
    for i in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(i)
        pos = conf.GetAtomPosition(i)
        element = atom.GetSymbol()
        
        coords.append([pos.x, pos.y, pos.z])
        
        # Print first 10 atoms
        if i < 10:
            print(f"{i:<6} {element:<8} {pos.x:>10.4f} {pos.y:>10.4f} {pos.z:>10.4f}")
    
    if mol.GetNumAtoms() > 10:
        print(f"... ({mol.GetNumAtoms() - 10} more atoms)")
    
    print("-" * 70)
    
    # Calculate molecular properties
    coords_array = np.array(coords)
    center = coords_array.mean(axis=0)
    radius = np.linalg.norm(coords_array - center, axis=0).max()
    
    print(f"\nMolecular Properties:")
    print(f"   Center of mass: ({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})")
    print(f"   Molecular radius: {radius:.2f} Å")
    print(f"   Molecular weight: {Descriptors.MolWt(mol):.2f} g/mol")
    print(f"   LogP (hydrophobicity): {Descriptors.MolLogP(mol):.2f}")
    
    return mol, coords_array


def save_as_pdb(mol, filename):
    """Save molecule as PDB file (can view in molecular viewers)."""
    from rdkit.Chem import AllChem
    
    # Write PDB file
    pdb_string = Chem.MolToPDBBlock(mol)
    
    with open(filename, 'w') as f:
        f.write(pdb_string)
    
    print(f"\n✅ Saved 3D structure to: {filename}")
    print(f"   You can view this file in:")
    print(f"   - PyMOL (pymol {filename})")
    print(f"   - VMD (vmd {filename})")
    print(f"   - Chimera")
    print(f"   - Online: https://molview.org (upload the file)")


def save_as_xyz(coords, elements, filename):
    """Save as XYZ file (simple format)."""
    with open(filename, 'w') as f:
        f.write(f"{len(coords)}\n")
        f.write(f"Generated from SMILES\n")
        
        for i, (coord, element) in enumerate(zip(coords, elements)):
            f.write(f"{element} {coord[0]:.6f} {coord[1]:.6f} {coord[2]:.6f}\n")
    
    print(f"✅ Saved XYZ format to: {filename}")


def main():
    print("="*70)
    print("PROOF: SMILES → 3D Molecular Structures")
    print("="*70)
    
    # Load ligands
    ligands_file = Path("data/raw/ligands/example_ligands.json")
    
    with open(ligands_file, 'r') as f:
        ligands = json.load(f)
    
    print(f"\nLoaded {len(ligands)} ligands from {ligands_file}")
    
    # Create output directory
    output_dir = Path("data/processed/ligand_3d_structures")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each ligand
    for name, smiles in ligands.items():
        mol, coords = smiles_to_3d(smiles, name)
        
        if mol is not None:
            # Save as PDB
            pdb_file = output_dir / f"{name}.pdb"
            save_as_pdb(mol, pdb_file)
            
            # Save as XYZ
            xyz_file = output_dir / f"{name}.xyz"
            elements = [mol.GetAtomWithIdx(i).GetSymbol() 
                       for i in range(mol.GetNumAtoms())]
            save_as_xyz(coords, elements, xyz_file)
            
            print()
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"✅ All ligands converted to 3D!")
    print(f"✅ Files saved to: {output_dir}/")
    print(f"\nTo view the structures:")
    print(f"   1. Download PyMOL: https://pymol.org")
    print(f"   2. Run: pymol {output_dir}/fasudil.pdb")
    print(f"   OR")
    print(f"   3. Visit: https://molview.org")
    print(f"   4. Upload any .pdb file from {output_dir}/")
    print("\nThese are REAL 3D molecular structures with actual coordinates!")


if __name__ == "__main__":
    main()
