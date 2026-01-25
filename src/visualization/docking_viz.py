#!/usr/bin/env python3
"""
3D Visualization System for Protein-Ligand Docking

Creates publication-quality visualizations showing:
1. Protein structure with binding site highlighted
2. Ligand docked into binding site
3. Protein-ligand contacts
4. Multiple conformations overlay

Uses matplotlib + RDKit for 2D/3D rendering.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyBboxPatch
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Draw
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

try:
    from Bio.PDB import PDBParser, PDBIO
    BIOPYTHON_AVAILABLE = True
except ImportError:
    BIOPYTHON_AVAILABLE = False


class DockingVisualizer:
    """Creates 3D visualizations of protein-ligand docking."""
    
    def __init__(self, output_dir: str = "results/figures"):
        """Initialize visualizer."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set publication-quality defaults
        plt.rcParams['figure.dpi'] = 300
        plt.rcParams['savefig.dpi'] = 300
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica']
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['figure.titlesize'] = 16
    
    def visualize_protein_structure(self, pdb_file: str, 
                                   binding_site_residues: Tuple[int, int] = (61, 95),
                                   title: str = "Alpha-Synuclein Structure"):
        """
        Visualize protein structure with binding site highlighted.
        
        Args:
            pdb_file: Path to PDB file
            binding_site_residues: Residue range for binding site
            title: Figure title
        """
        if not BIOPYTHON_AVAILABLE:
            print("⚠️  BioPython required for structure visualization")
            return None
        
        # Parse PDB
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure('protein', pdb_file)
        
        # Extract Cα coordinates
        ca_coords = []
        residue_ids = []
        
        for model in structure:
            for chain in model:
                for residue in chain:
                    if 'CA' in residue:
                        ca_coords.append(residue['CA'].coord)
                        residue_ids.append(residue.id[1])
        
        ca_coords = np.array(ca_coords)
        residue_ids = np.array(residue_ids)
        
        # Identify binding site
        in_binding_site = (residue_ids >= binding_site_residues[0]) & \
                         (residue_ids <= binding_site_residues[1])
        
        # Create figure
        fig = plt.figure(figsize=(16, 5))
        
        # Panel A: 3D structure (XY view)
        ax1 = fig.add_subplot(131)
        ax1.scatter(ca_coords[~in_binding_site, 0], 
                   ca_coords[~in_binding_site, 1],
                   c='lightblue', s=20, alpha=0.6, label='Protein')
        ax1.scatter(ca_coords[in_binding_site, 0],
                   ca_coords[in_binding_site, 1],
                   c='red', s=40, alpha=0.8, label=f'Binding Site\n(residues {binding_site_residues[0]}-{binding_site_residues[1]})')
        
        ax1.plot(ca_coords[:, 0], ca_coords[:, 1], 'gray', alpha=0.3, linewidth=0.5)
        ax1.set_xlabel('X (Å)', fontweight='bold')
        ax1.set_ylabel('Y (Å)', fontweight='bold')
        ax1.set_title('Top View (XY)', fontweight='bold')
        ax1.legend(frameon=True, loc='best')
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')
        
        # Panel B: Side view (XZ)
        ax2 = fig.add_subplot(132)
        ax2.scatter(ca_coords[~in_binding_site, 0],
                   ca_coords[~in_binding_site, 2],
                   c='lightblue', s=20, alpha=0.6)
        ax2.scatter(ca_coords[in_binding_site, 0],
                   ca_coords[in_binding_site, 2],
                   c='red', s=40, alpha=0.8)
        ax2.plot(ca_coords[:, 0], ca_coords[:, 2], 'gray', alpha=0.3, linewidth=0.5)
        ax2.set_xlabel('X (Å)', fontweight='bold')
        ax2.set_ylabel('Z (Å)', fontweight='bold')
        ax2.set_title('Side View (XZ)', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal')
        
        # Panel C: Residue profile
        ax3 = fig.add_subplot(133)
        colors = ['red' if is_bs else 'lightblue' for is_bs in in_binding_site]
        ax3.scatter(residue_ids, ca_coords[:, 1], c=colors, s=10, alpha=0.7)
        ax3.axvspan(binding_site_residues[0], binding_site_residues[1], 
                   alpha=0.2, color='red', label='Binding Site (NAC)')
        ax3.set_xlabel('Residue Number', fontweight='bold')
        ax3.set_ylabel('Y Coordinate (Å)', fontweight='bold')
        ax3.set_title('Binding Site Location', fontweight='bold')
        ax3.legend(frameon=True)
        ax3.grid(True, alpha=0.3)
        
        fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Save
        output_file = self.output_dir / "protein_structure.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✅ Saved: {output_file}")
        
        return fig
    
    def visualize_docking_pose(self, protein_pdb: str, ligand_smiles: str,
                              ligand_position: np.ndarray,
                              binding_site_residues: Tuple[int, int] = (61, 95),
                              affinity: float = -68.3,
                              title: str = "Protein-Ligand Docking"):
        """
        Visualize ligand docked to protein.
        
        Args:
            protein_pdb: Protein structure file
            ligand_smiles: Ligand SMILES string
            ligand_position: Ligand center position [x, y, z]
            binding_site_residues: Binding site range
            affinity: Binding affinity (kcal/mol)
            title: Figure title
        """
        if not (RDKIT_AVAILABLE and BIOPYTHON_AVAILABLE):
            print("⚠️  RDKit and BioPython required")
            return None
        
        # Load protein
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure('protein', protein_pdb)
        
        # Get protein coordinates
        protein_coords = []
        binding_site_coords = []
        
        for model in structure:
            for chain in model:
                for residue in chain:
                    resid = residue.id[1]
                    for atom in residue:
                        coords = atom.coord
                        protein_coords.append(coords)
                        
                        if binding_site_residues[0] <= resid <= binding_site_residues[1]:
                            binding_site_coords.append(coords)
        
        protein_coords = np.array(protein_coords)
        binding_site_coords = np.array(binding_site_coords)
        
        # Generate ligand 3D structure
        mol = Chem.MolFromSmiles(ligand_smiles)
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=42)
        AllChem.UFFOptimizeMolecule(mol)
        
        # Get ligand coordinates and center at position
        conf = mol.GetConformer()
        ligand_coords = np.array([list(conf.GetAtomPosition(i)) 
                                 for i in range(mol.GetNumAtoms())])
        ligand_center = ligand_coords.mean(axis=0)
        ligand_coords += (ligand_position - ligand_center)
        
        # Create figure
        fig = plt.figure(figsize=(16, 5))
        
        # Panel A: Full docking view
        ax1 = fig.add_subplot(131)
        ax1.scatter(protein_coords[:, 0], protein_coords[:, 1],
                   c='lightblue', s=1, alpha=0.3, label='Protein')
        ax1.scatter(binding_site_coords[:, 0], binding_site_coords[:, 1],
                   c='coral', s=5, alpha=0.5, label='Binding Site')
        ax1.scatter(ligand_coords[:, 0], ligand_coords[:, 1],
                   c='green', s=50, alpha=0.8, marker='o', 
                   edgecolors='darkgreen', linewidths=1.5, label='Ligand')
        
        # Add circle around ligand
        circle = Circle(ligand_position[:2], radius=10, 
                       fill=False, edgecolor='red', linewidth=2, 
                       linestyle='--', label='Search Box')
        ax1.add_patch(circle)
        
        ax1.set_xlabel('X (Å)', fontweight='bold')
        ax1.set_ylabel('Y (Å)', fontweight='bold')
        ax1.set_title('Docking Overview', fontweight='bold')
        ax1.legend(frameon=True, loc='best', fontsize=9)
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')
        
        # Panel B: Binding site closeup
        ax2 = fig.add_subplot(132)
        
        # Only show nearby protein atoms
        distances = np.linalg.norm(protein_coords - ligand_position, axis=1)
        nearby_mask = distances < 15.0
        nearby_coords = protein_coords[nearby_mask]
        
        ax2.scatter(nearby_coords[:, 0], nearby_coords[:, 1],
                   c='lightcoral', s=30, alpha=0.6, label='Nearby Protein')
        ax2.scatter(ligand_coords[:, 0], ligand_coords[:, 1],
                   c='green', s=80, alpha=0.9, marker='o',
                   edgecolors='darkgreen', linewidths=2, label='Ligand')
        
        # Draw contacts (< 4 Å)
        for lig_coord in ligand_coords:
            dists = np.linalg.norm(nearby_coords - lig_coord, axis=1)
            contacts = nearby_coords[dists < 4.0]
            
            for contact in contacts:
                ax2.plot([lig_coord[0], contact[0]], 
                        [lig_coord[1], contact[1]],
                        'gray', alpha=0.3, linewidth=0.5)
        
        ax2.set_xlabel('X (Å)', fontweight='bold')
        ax2.set_ylabel('Y (Å)', fontweight='bold')
        ax2.set_title('Binding Site Closeup', fontweight='bold')
        ax2.legend(frameon=True, fontsize=9)
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal')
        
        # Panel C: 2D ligand structure + info
        ax3 = fig.add_subplot(133)
        ax3.axis('off')
        
        # Draw ligand 2D structure
        mol_2d = Chem.MolFromSmiles(ligand_smiles)
        img = Draw.MolToImage(mol_2d, size=(300, 300))
        
        ax3.imshow(img)
        ax3.set_title('Ligand Structure', fontweight='bold', pad=10)
        
        # Add binding info text
        info_text = f"""
Binding Affinity: {affinity:.1f} kcal/mol
Position: ({ligand_position[0]:.1f}, {ligand_position[1]:.1f}, {ligand_position[2]:.1f}) Å
MW: {Chem.Descriptors.MolWt(mol_2d):.1f} g/mol
LogP: {Chem.Descriptors.MolLogP(mol_2d):.2f}
"""
        ax3.text(0.5, -0.1, info_text, transform=ax3.transAxes,
                fontsize=9, verticalalignment='top', horizontalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        fig.suptitle(f"{title} (Affinity: {affinity:.1f} kcal/mol)", 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Save
        output_file = self.output_dir / "docking_pose.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✅ Saved: {output_file}")
        
        return fig
    
    def visualize_ensemble_sampling(self, ensemble_dir: str,
                                   sampled_conformers: List[int],
                                   title: str = "Ensemble Conformational Sampling"):
        """
        Visualize which conformations were sampled during RL training.
        
        Args:
            ensemble_dir: Directory with ensemble PDB files
            sampled_conformers: List of conformer indices that were sampled
            title: Figure title
        """
        ensemble_path = Path(ensemble_dir)
        pdb_files = sorted(ensemble_path.glob("conformer_*.pdb"))
        
        if len(pdb_files) == 0:
            print(f"⚠️  No conformer files found in {ensemble_dir}")
            return None
        
        n_total = len(pdb_files)
        n_sampled = len(set(sampled_conformers))
        
        # Create sampling frequency histogram
        conformer_counts = {}
        for conf_id in sampled_conformers:
            conformer_counts[conf_id] = conformer_counts.get(conf_id, 0) + 1
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Panel A: Sampling histogram
        ax1 = axes[0, 0]
        all_ids = list(range(n_total))
        sampled_ids = list(conformer_counts.keys())
        counts = [conformer_counts.get(i, 0) for i in all_ids]
        
        colors = ['green' if c > 0 else 'lightgray' for c in counts]
        ax1.bar(all_ids, counts, color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
        ax1.set_xlabel('Conformer ID', fontweight='bold')
        ax1.set_ylabel('Sampling Frequency', fontweight='bold')
        ax1.set_title(f'Conformational Sampling ({n_sampled}/{n_total} sampled)', 
                     fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Panel B: Cumulative sampling
        ax2 = axes[0, 1]
        sorted_counts = sorted(counts, reverse=True)
        cumulative = np.cumsum(sorted_counts)
        cumulative_pct = 100 * cumulative / cumulative[-1]
        
        ax2.plot(range(len(cumulative_pct)), cumulative_pct, 
                'b-', linewidth=2, label='Cumulative Sampling')
        ax2.axhline(y=90, color='r', linestyle='--', label='90% Threshold')
        ax2.axhline(y=50, color='orange', linestyle='--', label='50% Threshold')
        ax2.set_xlabel('Number of Conformers', fontweight='bold')
        ax2.set_ylabel('Cumulative Sampling (%)', fontweight='bold')
        ax2.set_title('Sampling Coverage', fontweight='bold')
        ax2.legend(frameon=True)
        ax2.grid(True, alpha=0.3)
        
        # Panel C: Sampling statistics
        ax3 = axes[1, 0]
        ax3.axis('off')
        
        stats_text = f"""
SAMPLING STATISTICS

Total Conformations: {n_total}
Unique Sampled: {n_sampled} ({100*n_sampled/n_total:.1f}%)
Total Samples: {len(sampled_conformers)}

Most Sampled:
  Conformer {max(conformer_counts, key=conformer_counts.get)}: {max(conformer_counts.values())} times

Average Sampling:
  {len(sampled_conformers)/n_sampled:.1f} samples per conformer

Coverage:
  Top 10%: {sum(sorted_counts[:n_total//10])} samples
  Top 50%: {sum(sorted_counts[:n_total//2])} samples
"""
        
        ax3.text(0.1, 0.9, stats_text, transform=ax3.transAxes,
                fontsize=11, verticalalignment='top', family='monospace',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
        ax3.set_title('Statistics', fontweight='bold')
        
        # Panel D: Diversity pie chart
        ax4 = axes[1, 1]
        
        # Categorize sampling
        top_10_pct = int(n_total * 0.1)
        frequently_sampled = sum(1 for c in counts if c >= 5)
        occasionally_sampled = sum(1 for c in counts if 1 <= c < 5)
        never_sampled = sum(1 for c in counts if c == 0)
        
        sizes = [frequently_sampled, occasionally_sampled, never_sampled]
        labels = [f'Frequent (≥5×)\n{frequently_sampled}',
                 f'Occasional (1-4×)\n{occasionally_sampled}',
                 f'Never\n{never_sampled}']
        colors_pie = ['darkgreen', 'yellowgreen', 'lightgray']
        explode = (0.1, 0, 0)
        
        ax4.pie(sizes, explode=explode, labels=labels, colors=colors_pie,
               autopct='%1.1f%%', shadow=True, startangle=90)
        ax4.set_title('Sampling Distribution', fontweight='bold')
        
        fig.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        # Save
        output_file = self.output_dir / "ensemble_sampling.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✅ Saved: {output_file}")
        
        return fig


# Convenience function
def generate_all_docking_figures(protein_pdb: str,
                                ligand_smiles: str,
                                best_position: np.ndarray,
                                best_affinity: float,
                                ensemble_dir: str,
                                sampled_conformers: List[int],
                                output_dir: str = "results/figures"):
    """Generate all docking visualization figures."""
    
    print("="*70)
    print("GENERATING PUBLICATION FIGURES")
    print("="*70)
    
    viz = DockingVisualizer(output_dir=output_dir)
    
    # Figure 1: Protein structure
    print("\n1. Protein structure...")
    viz.visualize_protein_structure(protein_pdb)
    
    # Figure 2: Docking pose
    print("\n2. Docking pose...")
    viz.visualize_docking_pose(protein_pdb, ligand_smiles, 
                              best_position, affinity=best_affinity)
    
    # Figure 3: Ensemble sampling
    print("\n3. Ensemble sampling...")
    viz.visualize_ensemble_sampling(ensemble_dir, sampled_conformers)
    
    print("\n" + "="*70)
    print(f"✅ All figures saved to: {output_dir}/")
    print("="*70)


if __name__ == "__main__":
    # Demo
    print("DockingVisualizer module loaded successfully!")
    print("Use generate_all_docking_figures() to create visualizations.")
