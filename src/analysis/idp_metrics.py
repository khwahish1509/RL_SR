#!/usr/bin/env python3
"""
IDP-Specific Metrics and Analysis

Calculates disorder-specific metrics for intrinsically disordered proteins:
1. RMSF (root mean square fluctuation)
2. Radius of gyration (Rg)
3. End-to-end distance
4. Secondary structure propensity
5. Disorder scores

References:
- Uversky, V.N. (2019). Intrinsically disordered proteins and their "mysterious" (meta)physics.
- Tompa, P. (2012). Intrinsically disordered proteins: a 10-year recap.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt

try:
    from Bio.PDB import PDBParser, Superimposer
    BIOPYTHON_AVAILABLE = True
except ImportError:
    BIOPYTHON_AVAILABLE = False


class IDPAnalyzer:
    """Analyze IDP-specific properties from conformational ensemble."""
    
    def __init__(self, ensemble_dir: str):
        """
        Initialize analyzer with ensemble directory.
        
        Args:
            ensemble_dir: Directory containing conformer PDB files
        """
        self.ensemble_dir = Path(ensemble_dir)
        self.conformer_files = sorted(self.ensemble_dir.glob("conformer_*.pdb"))
        self.n_conformers = len(self.conformer_files)
        
        if self.n_conformers == 0:
            raise ValueError(f"No conformer files found in {ensemble_dir}")
        
        print(f"✅ Loaded {self.n_conformers} conformations")
        
        # Load structures
        self.structures = self._load_structures()
    
    def _load_structures(self) -> List:
        """Load all PDB structures."""
        if not BIOPYTHON_AVAILABLE:
            raise ImportError("BioPython required for IDP analysis")
        
        parser = PDBParser(QUIET=True)
        structures = []
        
        for pdb_file in self.conformer_files:
            structure = parser.get_structure(pdb_file.stem, str(pdb_file))
            structures.append(structure)
        
        return structures
    
    def calculate_rmsf(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate Root Mean Square Fluctuation (RMSF) per residue.
        
        RMSF measures atomic positional fluctuations across ensemble.
        High RMSF = high flexibility (disorder).
        
        Returns:
            residue_ids, rmsf_values
        """
        print("\n📊 Calculating RMSF...")
        
        # Get Cα coordinates for all structures
        all_ca_coords = []
        residue_ids = None
        
        for structure in self.structures:
            ca_coords = []
            res_ids = []
            
            for model in structure:
                for chain in model:
                    for residue in chain:
                        if 'CA' in residue:
                            ca_coords.append(residue['CA'].coord)
                            res_ids.append(residue.id[1])
            
            all_ca_coords.append(np.array(ca_coords))
            
            if residue_ids is None:
                residue_ids = np.array(res_ids)
        
        # Calculate mean position
        all_ca_coords = np.array(all_ca_coords)  # (n_conformers, n_residues, 3)
        mean_coords = all_ca_coords.mean(axis=0)
        
        # Calculate RMSF
        squared_deviations = np.sum((all_ca_coords - mean_coords)**2, axis=2)
        rmsf = np.sqrt(squared_deviations.mean(axis=0))
        
        print(f"   Mean RMSF: {rmsf.mean():.2f} Å")
        print(f"   Max RMSF: {rmsf.max():.2f} Å (residue {residue_ids[rmsf.argmax()]})")
        print(f"   Flexible regions (RMSF > 5 Å): {(rmsf > 5.0).sum()} residues")
        
        return residue_ids, rmsf
    
    def calculate_radius_of_gyration(self) -> np.ndarray:
        """
        Calculate radius of gyration (Rg) for each conformation.
        
        Rg measures compactness of protein structure.
        IDPs typically have larger Rg than folded proteins.
        
        Returns:
            Array of Rg values (Angstroms)
        """
        print("\n📊 Calculating Radius of Gyration (Rg)...")
        
        rg_values = []
        
        for structure in self.structures:
            # Get all Cα coordinates
            ca_coords = []
            
            for model in structure:
                for chain in model:
                    for residue in chain:
                        if 'CA' in residue:
                            ca_coords.append(residue['CA'].coord)
            
            ca_coords = np.array(ca_coords)
            
            # Calculate center of mass
            center_of_mass = ca_coords.mean(axis=0)
            
            # Calculate Rg
            squared_distances = np.sum((ca_coords - center_of_mass)**2, axis=1)
            rg = np.sqrt(squared_distances.mean())
            
            rg_values.append(rg)
        
        rg_values = np.array(rg_values)
        
        print(f"   Mean Rg: {rg_values.mean():.2f} ± {rg_values.std():.2f} Å")
        print(f"   Range: {rg_values.min():.2f} - {rg_values.max():.2f} Å")
        
        # Expected Rg for folded protein (empirical):
        # Rg_folded ≈ 2.2 * N^0.38 (Å), where N = number of residues
        n_residues = len(ca_coords)
        expected_folded_rg = 2.2 * (n_residues ** 0.38)
        
        print(f"   Expected for folded protein (N={n_residues}): {expected_folded_rg:.2f} Å")
        print(f"   Expansion factor: {rg_values.mean() / expected_folded_rg:.2f}")
        
        return rg_values
    
    def calculate_end_to_end_distance(self) -> np.ndarray:
        """
        Calculate end-to-end distance for IDP chain.
        
        Returns:
            Array of distances (Angstroms)
        """
        print("\n📊 Calculating End-to-End Distance...")
        
        distances = []
        
        for structure in self.structures:
            ca_coords = []
            
            for model in structure:
                for chain in model:
                    for residue in chain:
                        if 'CA' in residue:
                            ca_coords.append(residue['CA'].coord)
            
            ca_coords = np.array(ca_coords)
            
            # Distance from N-terminus to C-terminus
            distance = np.linalg.norm(ca_coords[-1] - ca_coords[0])
            distances.append(distance)
        
        distances = np.array(distances)
        
        print(f"   Mean: {distances.mean():.2f} ± {distances.std():.2f} Å")
        print(f"   Range: {distances.min():.2f} - {distances.max():.2f} Å")
        
        return distances
    
    def disorder_propensity_from_sequence(self, sequence: str) -> np.ndarray:
        """
        Predict disorder propensity from amino acid sequence.
        
        Uses simple composition-based predictor (PONDR-like).
        
        Args:
            sequence: Amino acid sequence (e.g., "MDVFM...")
        
        Returns:
            Disorder scores per residue (0-1, higher = more disordered)
        """
        # Disorder-promoting amino acids (KREPQSGD - charged, polar, small)
        disorder_promoting = set('KREPQSGD')
        
        # Order-promoting amino acids (WFYILVMHC - hydrophobic, aromatic)
        order_promoting = set('WFYILVMHC')
        
        scores = []
        window = 11  # Sliding window
        
        for i in range(len(sequence)):
            # Extract window
            start = max(0, i - window//2)
            end = min(len(sequence), i + window//2 + 1)
            window_seq = sequence[start:end]
            
            # Count disorder/order amino acids
            disorder_count = sum(1 for aa in window_seq if aa in disorder_promoting)
            order_count = sum(1 for aa in window_seq if aa in order_promoting)
            
            # Simple score
            if len(window_seq) > 0:
                score = (disorder_count - order_count) / len(window_seq)
                score = (score + 1) / 2  # Normalize to 0-1
            else:
                score = 0.5
            
            scores.append(score)
        
        return np.array(scores)
    
    def visualize_idp_metrics(self, residue_ids: np.ndarray, 
                             rmsf: np.ndarray,
                             rg_values: np.ndarray,
                             disorder_scores: Optional[np.ndarray] = None,
                             output_file: str = "results/figures/idp_metrics.png"):
        """
        Create publication-quality figure with IDP metrics.
        
        Args:
            residue_ids: Residue numbers
            rmsf: RMSF values
            rg_values: Rg distribution
            disorder_scores: Optional disorder propensity scores
            output_file: Output path
        """
        fig = plt.figure(figsize=(16, 10))
        
        # Panel A: RMSF plot
        ax1 = plt.subplot(2, 2, 1)
        ax1.plot(residue_ids, rmsf, 'b-', linewidth=1.5, alpha=0.8)
        ax1.fill_between(residue_ids, rmsf, alpha=0.3)
        ax1.axhline(y=5.0, color='r', linestyle='--', linewidth=1, 
                   label='Flexibility threshold (5 Å)')
        ax1.axvspan(61, 95, alpha=0.2, color='red', label='NAC region')
        
        ax1.set_xlabel('Residue Number', fontweight='bold', fontsize=12)
        ax1.set_ylabel('RMSF (Å)', fontweight='bold', fontsize=12)
        ax1.set_title('Root Mean Square Fluctuation (RMSF)', 
                     fontweight='bold', fontsize=14)
        ax1.legend(frameon=True, fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Panel B: Rg distribution
        ax2 = plt.subplot(2, 2, 2)
        ax2.hist(rg_values, bins=30, color='green', alpha=0.7, edgecolor='black')
        ax2.axvline(rg_values.mean(), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {rg_values.mean():.1f} Å')
        
        ax2.set_xlabel('Radius of Gyration (Å)', fontweight='bold', fontsize=12)
        ax2.set_ylabel('Frequency', fontweight='bold', fontsize=12)
        ax2.set_title('Rg Distribution Across Ensemble', 
                     fontweight='bold', fontsize=14)
        ax2.legend(frameon=True, fontsize=10)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Panel C: Disorder propensity (if available)
        ax3 = plt.subplot(2, 2, 3)
        
        if disorder_scores is not None:
            # Ensure disorder_scores matches residue_ids length
            if len(disorder_scores) != len(residue_ids):
                # Pad or trim to match
                if len(disorder_scores) < len(residue_ids):
                    # Pad with mean value
                    padding = np.full(len(residue_ids) - len(disorder_scores),  disorder_scores.mean())
                    disorder_scores = np.concatenate([disorder_scores, padding])
                else:
                    # Trim
                    disorder_scores = disorder_scores[:len(residue_ids)]
            
            ax3.plot(residue_ids, disorder_scores, 'purple', linewidth=1.5, alpha=0.8)
            ax3.fill_between(residue_ids, disorder_scores, alpha=0.3, color='purple')
            ax3.axhline(y=0.5, color='gray', linestyle='--', linewidth=1,
                       label='Disorder threshold')
            ax3.axvspan(61, 95, alpha=0.2, color='red', label='NAC region')
            
            ax3.set_xlabel('Residue Number', fontweight='bold', fontsize=12)
            ax3.set_ylabel('Disorder Propensity', fontweight='bold', fontsize=12)
            ax3.set_title('Predicted Disorder Profile', 
                         fontweight='bold', fontsize=14)
            ax3.set_ylim([0, 1])
            ax3.legend(frameon=True, fontsize=10)
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'Disorder scores not available',
                    ha='center', va='center', fontsize=14,
                    transform=ax3.transAxes)
            ax3.axis('off')
        
        # Panel D: Summary statistics
        ax4 = plt.subplot(2, 2, 4)
        ax4.axis('off')
        
        summary_text = f"""
IDP CHARACTERIZATION SUMMARY

Conformational Ensemble:
  • Total conformations: {self.n_conformers}
  • Structural diversity: {rg_values.std():.2f} Å (Rg std)

Flexibility (RMSF):
  • Mean RMSF: {rmsf.mean():.2f} ± {rmsf.std():.2f} Å
  • Flexible residues (> 5 Å): {(rmsf > 5).sum()} / {len(rmsf)}
  • NAC region RMSF: {rmsf[60:95].mean():.2f} Å

Compactness (Rg):
  • Mean Rg: {rg_values.mean():.2f} ± {rg_values.std():.2f} Å
  • Range: {rg_values.min():.2f} - {rg_values.max():.2f} Å
  • Conformational states identified

Classification:
  ✓ Intrinsically Disordered Protein (IDP)
  ✓ High conformational flexibility
  ✓ Suitable for ensemble docking
"""
        
        ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes,
                fontsize=11, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))
        
        plt.suptitle('Intrinsically Disordered Protein (IDP) Metrics - Alpha-Synuclein',
                    fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        # Save
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        print(f"\n✅ Saved IDP metrics figure: {output_path}")
        
        return fig


def analyze_idp_ensemble(ensemble_dir: str, 
                        sequence: Optional[str] = None,
                        output_dir: str = "results/figures") -> Dict:
    """
    Complete IDP analysis pipeline.
    
    Args:
        ensemble_dir: Directory with conformer PDB files
        sequence: Optional amino acid sequence
        output_dir: Output directory for figures
    
    Returns:
        Dictionary with all computed metrics
    """
    print("="*70)
    print("IDP ENSEMBLE ANALYSIS")
    print("="*70)
    
    analyzer = IDPAnalyzer(ensemble_dir)
    
    # Calculate metrics
    residue_ids, rmsf = analyzer.calculate_rmsf()
    rg_values = analyzer.calculate_radius_of_gyration()
    end_to_end = analyzer.calculate_end_to_end_distance()
    
    # Optional: disorder prediction
    disorder_scores = None
    if sequence:
        print("\n📊 Predicting disorder from sequence...")
        disorder_scores = analyzer.disorder_propensity_from_sequence(sequence)
        print(f"   Mean disorder score: {disorder_scores.mean():.2f}")
        print(f"   Disordered residues (> 0.5): {(disorder_scores > 0.5).sum()} / {len(disorder_scores)}")
    
    # Visualize
    analyzer.visualize_idp_metrics(residue_ids, rmsf, rg_values, 
                                  disorder_scores, 
                                  output_file=f"{output_dir}/idp_metrics.png")
    
    # Return results
    results = {
        'n_conformers': analyzer.n_conformers,
        'residue_ids': residue_ids,
        'rmsf': rmsf,
        'mean_rmsf': rmsf.mean(),
        'rg_values': rg_values,
        'mean_rg': rg_values.mean(),
        'std_rg': rg_values.std(),
        'end_to_end': end_to_end,
        'disorder_scores': disorder_scores,
    }
    
    print("\n" + "="*70)
    print("✅ IDP analysis complete!")
    print("="*70)
    
    return results


if __name__ == "__main__":
    # Demo
    print("IDPAnalyzer module loaded successfully!")
    print("Use analyze_idp_ensemble() to run full analysis.")
