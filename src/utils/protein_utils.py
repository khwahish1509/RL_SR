"""Utility functions for protein structure handling and analysis."""

import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path

try:
    from Bio import PDB
    from Bio.PDB import PDBIO, Structure
    BIOPYTHON_AVAILABLE = True
except ImportError:
    BIOPYTHON_AVAILABLE = False
    print("Warning: BioPython not installed. Protein utilities limited.")


class ProteinStructure:
    """Wrapper for protein structure handling."""

    def __init__(self, pdb_path: str = None, structure: "Structure" = None):
        """
        Initialize protein structure.

        Args:
            pdb_path: Path to PDB file
            structure: BioPython Structure object
        """
        if not BIOPYTHON_AVAILABLE:
            raise ImportError("BioPython required for protein utilities")

        self.parser = PDB.PDBParser(QUIET=True)

        if pdb_path:
            self.structure = self.parser.get_structure("protein", pdb_path)
            self.path = Path(pdb_path)
        elif structure:
            self.structure = structure
            self.path = None
        else:
            raise ValueError("Must provide either pdb_path or structure")

        self.model = self.structure[0]  # First model

    def get_ca_coords(self) -> np.ndarray:
        """Get CA (alpha carbon) coordinates."""
        ca_coords = []
        for chain in self.model:
            for residue in chain:
                if "CA" in residue:
                    ca_coords.append(residue["CA"].get_coord())
        return np.array(ca_coords)

    def get_all_atom_coords(self) -> np.ndarray:
        """Get all heavy atom coordinates."""
        coords = []
        for chain in self.model:
            for residue in chain:
                for atom in residue:
                    if atom.element != "H":  # Skip hydrogens
                        coords.append(atom.get_coord())
        return np.array(coords)

    def calculate_rmsd(self, other: "ProteinStructure", align: bool = True) -> float:
        """
        Calculate RMSD between this structure and another.

        Args:
            other: Another ProteinStructure
            align: Whether to align structures first

        Returns:
            RMSD value in Angstroms
        """
        coords1 = self.get_ca_coords()
        coords2 = other.get_ca_coords()

        if len(coords1) != len(coords2):
            raise ValueError("Structures have different number of CA atoms")

        if align:
            coords1, coords2 = self._align_coords(coords1, coords2)

        return np.sqrt(np.mean(np.sum((coords1 - coords2) ** 2, axis=1)))

    def _align_coords(
        self, coords1: np.ndarray, coords2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Align two coordinate sets using Kabsch algorithm."""
        # Center coordinates
        center1 = coords1.mean(axis=0)
        center2 = coords2.mean(axis=0)
        coords1_centered = coords1 - center1
        coords2_centered = coords2 - center2

        # Compute rotation matrix
        H = coords1_centered.T @ coords2_centered
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T

        # Handle reflection case
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        # Apply rotation
        coords1_aligned = coords1_centered @ R.T + center2

        return coords1_aligned, coords2_centered + center2

    def calculate_rmsf(self, ensemble: List["ProteinStructure"]) -> np.ndarray:
        """
        Calculate RMSF (root mean square fluctuation) per residue.

        Args:
            ensemble: List of ProteinStructure objects

        Returns:
            RMSF array (per CA atom)
        """
        # Get all CA coordinates
        all_coords = np.array([struct.get_ca_coords() for struct in ensemble])

        # Calculate mean structure
        mean_coords = all_coords.mean(axis=0)

        # Calculate fluctuations
        deviations = all_coords - mean_coords
        rmsf = np.sqrt(np.mean(np.sum(deviations**2, axis=2), axis=0))

        return rmsf

    def get_radius_of_gyration(self) -> float:
        """Calculate radius of gyration."""
        coords = self.get_ca_coords()
        center = coords.mean(axis=0)
        rg = np.sqrt(np.mean(np.sum((coords - center) ** 2, axis=1)))
        return rg

    def save(self, output_path: str):
        """Save structure to PDB file."""
        io = PDBIO()
        io.set_structure(self.structure)
        io.save(output_path)


def load_ensemble(pdb_dir: str, pattern: str = "*.pdb") -> List[ProteinStructure]:
    """
    Load ensemble of PDB structures from directory.

    Args:
        pdb_dir: Directory containing PDB files
        pattern: Glob pattern for PDB files

    Returns:
        List of ProteinStructure objects
    """
    pdb_files = sorted(Path(pdb_dir).glob(pattern))
    ensemble = [ProteinStructure(pdb_path=str(pdb)) for pdb in pdb_files]
    return ensemble


def calculate_contact_map(structure: ProteinStructure, cutoff: float = 8.0) -> np.ndarray:
    """
    Calculate residue contact map.

    Args:
        structure: ProteinStructure object
        cutoff: Distance cutoff in Angstroms

    Returns:
        Binary contact map matrix
    """
    ca_coords = structure.get_ca_coords()
    n_residues = len(ca_coords)

    # Calculate pairwise distances
    contact_map = np.zeros((n_residues, n_residues))
    for i in range(n_residues):
        for j in range(i + 1, n_residues):
            dist = np.linalg.norm(ca_coords[i] - ca_coords[j])
            if dist < cutoff:
                contact_map[i, j] = 1
                contact_map[j, i] = 1

    return contact_map


def extract_disorder_annotations(disprot_data: Dict) -> Dict[str, List[Tuple[int, int]]]:
    """
    Extract disorder region annotations from DisProt data.

    Args:
        disprot_data: Dictionary with DisProt annotation data

    Returns:
        Dictionary mapping region types to (start, end) tuples
    """
    disorder_regions = {
        "disordered": [],
        "ordered": [],
        "binding": [],
    }

    # This is a placeholder - actual implementation would parse DisProt format
    # For alpha-synuclein DP00070: 100% disordered, 140 residues
    disorder_regions["disordered"].append((1, 140))

    return disorder_regions
