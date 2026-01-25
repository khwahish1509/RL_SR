#!/usr/bin/env python3
"""
Demonstrate how the binding box is calculated from the protein structure.
Shows actual coordinates and visualization.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from src.utils.docking_utils import ProductionDockingScorer


def visualize_binding_box():
    """Show how binding box is calculated."""
    
    print("="*70)
    print("HOW THE BINDING BOX IS CALCULATED")
    print("="*70)
    
    # Load protein
    protein_pdb = "data/raw/ped/alpha_synuclein.pdb"
    
    print(f"\n1. Loading protein: {protein_pdb}")
    scorer = ProductionDockingScorer(protein_pdb)
    
    print(f"\n2. Protein statistics:")
    print(f"   Total atoms: {len(scorer.protein_coords)}")
    print(f"   Protein extends from:")
    
    min_coords = scorer.protein_coords.min(axis=0)
    max_coords = scorer.protein_coords.max(axis=0)
    
    print(f"      X: {min_coords[0]:.2f} to {max_coords[0]:.2f} Å")
    print(f"      Y: {min_coords[1]:.2f} to {max_coords[1]:.2f} Å")
    print(f"      Z: {min_coords[2]:.2f} to {max_coords[2]:.2f} Å")
    
    protein_size = max_coords - min_coords
    print(f"   Protein size: {protein_size[0]:.1f} × {protein_size[1]:.1f} × {protein_size[2]:.1f} Å")
    
    # Calculate binding site center
    print(f"\n3. Finding binding site (NAC region):")
    print(f"   NAC region = residues 61-95")
    print(f"   (This is the known drug-binding region for alpha-synuclein)")
    
    binding_site_residues = (61, 95)
    binding_site_center = scorer.get_binding_site_center(binding_site_residues)
    
    print(f"\n4. Binding site center calculated:")
    print(f"   Center: ({binding_site_center[0]:.2f}, {binding_site_center[1]:.2f}, {binding_site_center[2]:.2f}) Å")
    
    # Define search box
    box_size = 20.0  # Angstroms
    print(f"\n5. Create search box around binding site:")
    print(f"   Box size: {box_size} Å")
    print(f"   Box center: ({binding_site_center[0]:.2f}, {binding_site_center[1]:.2f}, {binding_site_center[2]:.2f})")
    
    # Calculate box boundaries
    half_box = box_size / 2
    box_min = binding_site_center - half_box
    box_max = binding_site_center + half_box
    
    print(f"\n6. Box boundaries:")
    print(f"   X: {box_min[0]:.2f} to {box_max[0]:.2f} Å")
    print(f"   Y: {box_min[1]:.2f} to {box_max[1]:.2f} Å")
    print(f"   Z: {box_min[2]:.2f} to {box_max[2]:.2f} Å")
    print(f"   Volume: {box_size**3:.0f} ų (cubic Angstroms)")
    
    # Count atoms in box
    in_box = np.all(
        (scorer.protein_coords >= box_min) & 
        (scorer.protein_coords <= box_max),
        axis=1
    )
    n_atoms_in_box = in_box.sum()
    
    print(f"\n7. Atoms within search box:")
    print(f"   {n_atoms_in_box} out of {len(scorer.protein_coords)} protein atoms")
    print(f"   ({100*n_atoms_in_box/len(scorer.protein_coords):.1f}% of protein)")
    
    # Show example drug placement
    print(f"\n8. RL Agent searches within this box:")
    print(f"   Agent tries positions like:")
    
    # Generate some example positions
    np.random.seed(42)
    for i in range(5):
        random_pos = binding_site_center + np.random.randn(3) * 5.0
        distance = np.linalg.norm(random_pos - binding_site_center)
        
        # Check if in box
        in_box = np.all((random_pos >= box_min) & (random_pos <= box_max))
        status = "✓ (in box)" if in_box else "✗ (outside box)"
        
        print(f"      Position {i+1}: ({random_pos[0]:>6.1f}, {random_pos[1]:>6.1f}, {random_pos[2]:>6.1f}) "
              f"[{distance:>5.1f} Å from center] {status}")
    
    # Visual ASCII representation
    print(f"\n{'='*70}")
    print("VISUAL REPRESENTATION (2D slice):")
    print(f"{'='*70}")
    print("""
    Entire Protein (~100 Å length):
    ═══════════════════════════════════════════════════════════════
    
              Search Box (20 Å × 20 Å × 20 Å):
              ┌─────────────────────┐
              │     Binding Site    │
              │         ●           │  ← Center = (242, 43, -22)
              │    NAC region       │
              │   (residues 61-95)  │
              └─────────────────────┘
    
    Agent explores ONLY within this box to find best drug position!
    """)
    
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"✓ Load protein PDB file → {len(scorer.protein_coords)} atoms")
    print(f"✓ Find binding site → residues 61-95 (NAC region)")
    print(f"✓ Calculate center → average of all atoms in those residues")
    print(f"✓ Define search box → 20 Å cube around center")
    print(f"✓ RL agent explores → only within this 20×20×20 Å box")
    print(f"\nThis focuses the search on the relevant region!")


if __name__ == "__main__":
    visualize_binding_box()
