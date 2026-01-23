"""
Utilities for loading and managing protein ensembles.
"""

import numpy as np
from pathlib import Path
from typing import List, Dict, Any
import glob

try:
    from Bio import PDB
    BIOPYTHON_AVAILABLE = True
except ImportError:
    BIOPYTHON_AVAILABLE = False
    print("Warning: BioPython not available. Install with: pip install biopython")


def load_ensemble(ensemble_dir: str) -> List[str]:
    """
    Load protein ensemble from directory of PDB files.
    
    Args:
        ensemble_dir: Directory containing PDB files
        
    Returns:
        List of PDB file paths
    """
    ensemble_dir = Path(ensemble_dir)
    
    if not ensemble_dir.exists():
        raise FileNotFoundError(f"Ensemble directory not found: {ensemble_dir}")
    
    # Find all PDB files
    pdb_files = sorted(glob.glob(str(ensemble_dir / "*.pdb")))
    
    if len(pdb_files) == 0:
        raise ValueError(f"No PDB files found in {ensemble_dir}")
    
    print(f"✅ Loaded {len(pdb_files)} conformations from {ensemble_dir}")
    
    return pdb_files


def create_simple_ensemble(base_pdb: str, n_conformers: int = 10, 
                          output_dir: str = None) -> List[str]:
    """
    Create a simple ensemble by perturbing a base structure.
    Useful for quick testing without downloading full NMR ensemble.
    
    Args:
        base_pdb: Path to base PDB file
        n_conformers: Number of conformers to generate
        output_dir: Directory to save ensemble (default: data/raw/ped/ensemble/)
        
   Returns:
        List of generated PDB file paths
    """
    if not BIOPYTHON_AVAILABLE:
        raise ImportError("BioPython required. Install with: pip install biopython")
    
    base_pdb = Path(base_pdb)
    if output_dir is None:
        output_dir = base_pdb.parent / "ensemble"
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load base structure
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure("base", str(base_pdb))
    
    ensemble_paths = []
    
    for i in range(n_conformers):
        # Create copy
        new_structure = structure.copy()
        
        # Add random perturbations to coordinates
        for model in new_structure:
            for chain in model:
                for residue in chain:
                    for atom in residue:
                        # Small random displacement (0.5-2.0 Angstrom)
                        perturbation = np.random.randn(3) * np.random.uniform(0.5, 2.0)
                        atom.coord += perturbation
        
        # Save
        output_file = output_dir / f"conformer_{i:03d}.pdb"
        io = PDB.PDBIO()
        io.set_structure(new_structure)
        io.save(str(output_file))
        
        ensemble_paths.append(str(output_file))
    
    print(f"✅ Generated {n_conformers} conformers in {output_dir}")
    
    return ensemble_paths


def get_ensemble_statistics(ensemble_paths: List[str]) -> Dict[str, Any]:
    """
    Calculate statistics for protein ensemble.
    
    Args:
        ensemble_paths: List of PDB file paths
        
    Returns:
        Dictionary with ensemble statistics
    """
    if not BIOPYTHON_AVAILABLE:
        return {"error": "BioPython not available"}
    
    parser = PDB.PDBParser(QUIET=True)
    
    # Load all structures
    structures = []
    for path in ensemble_paths:
        try:
            struct = parser.get_structure("ensemble", path)
            structures.append(struct)
        except:
            continue
    
    if len(structures) == 0:
        return {"error": "No valid structures loaded"}
    
    # Calculate RMSD matrix
    from Bio.PDB import Superimposer
    
    rmsds = []
    ref_atoms = list(structures[0].get_atoms())
    
    for struct in structures[1:]:
        super_imposer = Superimposer()
        alt_atoms = list(struct.get_atoms())
        
        # Match atom counts
        min_atoms = min(len(ref_atoms), len(alt_atoms))
        
        try:
            super_imposer.set_atoms(ref_atoms[:min_atoms], alt_atoms[:min_atoms])
            rmsds.append(super_imposer.rms)
        except:
            continue
    
    stats = {
        "n_conformers": len(structures),
        "mean_rmsd": float(np.mean(rmsds)) if rmsds else 0.0,
        "std_rmsd": float(np.std(rmsds)) if rmsds else 0.0,
        "max_rmsd": float(np.max(rmsds)) if rmsds else 0.0,
    }
    
    return stats


# Example usage
if __name__ == "__main__":
    # Test with existing alpha-synuclein structure
    base_pdb = "data/raw/ped/alpha_synuclein.pdb"
    
    # Create simple ensemble
    ensemble = create_simple_ensemble(base_pdb, n_conformers=20)
    
    # Get statistics
    stats = get_ensemble_statistics(ensemble)
    print(f"\nEnsemble Statistics:")
    print(f"  Conformers: {stats['n_conformers']}")
    print(f"  Mean RMSD: {stats['mean_rmsd']:.2f} Å")
    print(f"  Max RMSD: {stats['max_rmsd']:.2f} Å")
