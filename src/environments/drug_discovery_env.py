"""Drug discovery environment for molecule generation and optimization."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional, List

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen, Lipinski
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("Warning: RDKit not available. Drug discovery env will use simplified mode.")


class DrugDiscoveryEnv(gym.Env):
    """
    Environment for drug molecule generation and optimization.
    
    State: Molecular graph representation (SMILES, fingerprints, descriptors)
    Action: Molecular edits (add/remove atoms, modify bonds)
    Reward: Multi-objective (affinity, drug-likeness, BBB permeability)
    
    Simplified version: Operates on molecular descriptors rather than graph structure.
    """
    
    def __init__(
        self,
        max_steps: int = 20,
        affinity_weight: float = 0.7,
        druglikeness_weight: float = 0.3,
        use_rdkit: bool = RDKIT_AVAILABLE,
    ):
        """
        Initialize drug discovery environment.
        
        Args:
            max_steps: Max modification steps
            affinity_weight: Weight for predicted affinity in reward
            druglikeness_weight: Weight for drug-likeness
            use_rdkit: Whether to use RDKit (if available)
        """
        super().__init__()
        
        self.max_steps = max_steps
        self.affinity_weight = affinity_weight
        self.druglikeness_weight = druglikeness_weight
        self.use_rdkit = use_rdkit and RDKIT_AVAILABLE
        
        # Simplified state: molecular descriptors
        # [MW, LogP, TPSA, HBD, HBA, RotatableBonds, AromaticRings, ...]
        self.descriptor_dim = 10
        
        self.observation_space = spaces.Box(
            low=0.0,
            high=10.0,
            shape=(self.descriptor_dim,),
            dtype=np.float32
        )
        
        # Action: modify descriptors (simplified)
        self.action_space = spaces.Box(
            low=-0.5,
            high=0.5,
            shape=(self.descriptor_dim,),
            dtype=np.float32
        )
        
        self.current_step = 0
        self.state = None
        self.smiles = None
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Initialize with a simple starting molecule (benzene-like)
        # Descriptors: [MW, LogP, TPSA, HBD, HBA, RotBonds, Rings, Charge, Aromatic, Complexity]
        self.state = np.array([
            2.0,   # MW (scaled, ~200 Da)
            2.0,   # LogP
            0.5,   # TPSA (scaled, ~50 Ų)
            0.5,   # HBD
            0.5,   # HBA
            1.0,   # Rotatable bonds
            1.0,   # Aromatic rings
            0.0,   # Net charge
            0.7,   # Aromaticity fraction
            0.5,   # Complexity score
        ], dtype=np.float32)
        
        self.current_step = 0
        self.smiles = "c1ccccc1"  # Benzene template
        
        return self.state.copy(), {}
    
    def step(self, action):
        # Modify molecular descriptors
        self.state += action * 0.2
        
        # Enforce physical constraints
        self.state = np.clip(self.state, 0.0, 10.0)
        
        # Ensure integer-like values for counts
        self.state[3:7] = np.round(self.state[3:7])  # HBD, HBA, RotBonds, Rings
        
        # Compute reward
        reward = self._compute_reward()
        
        self.current_step += 1
        terminated = False  # No explicit termination
        truncated = self.current_step >= self.max_steps
        
        info = self._get_info()
        
        return self.state.copy(), reward, terminated, truncated, info
    
    def _compute_reward(self) -> float:
        """
        Multi-objective reward.
        
        Components:
        1. Predicted affinity (from SR equation)
        2. Drug-likeness (Lipinski's Rule of Five)
        3. Optional: BBB permeability, toxicity prediction
        """
        # 1. Affinity prediction (simplified SR-like equation)
        # Affinity ~ -a*MW - b*LogP + c*TPSA
        affinity = self._predict_affinity(self.state)
        
        # Normalize to 0-1 range (assuming affinity in -80 to 0 range)
        affinity_score = (affinity + 80) / 80.0
        
        # 2. Drug-likeness score
        druglikeness = self._compute_druglikeness(self.state)
        
        # Combined reward
        reward = (
            self.affinity_weight * affinity_score +
            self.druglikeness_weight * druglikeness
        )
        
        return float(reward)
    
    def _predict_affinity(self, descriptors: np.ndarray) -> float:
        """
        Predict binding affinity from descriptors.
        
        In full implementation, this would use SR-derived equation.
        For now, simplified model.
        """
        mw, logp, tpsa, hbd, hba, rotbonds = descriptors[:6]
        
        # Simplified affinity model (target: -58 kcal/mol for good binders)
        # Prefer moderate MW, LogP, some H-bonding
        affinity = (
            -2.0 * mw          # Lower MW preferred (scaled)
            - 5.0 * logp       # Moderate hydrophobicity
            + 3.0 * tpsa       # Polar surface area helps
            + 2.0 * hbd        # H-bond donors
            + 2.0 * hba        # H-bond acceptors
            - 1.0 * rotbonds   # Rigidity helps binding
        )
        
        # Clip to realistic range
        affinity = np.clip(affinity, -80.0, 0.0)
        
        return float(affinity)
    
    def _compute_druglikeness(self, descriptors: np.ndarray) -> float:
        """
        Compute drug-likeness score based on Lipinski's Rule of Five.
        
        Rules:
        - MW < 500 Da
        - LogP < 5
        - HBD <= 5
        - HBA <= 10
        """
        mw, logp, tpsa, hbd, hba = descriptors[:5]
        
        # De-scale MW (was scaled to ~0-10 range, representing 0-1000 Da)
        mw_actual = mw * 100
        
        violations = 0
        
        if mw_actual > 500:
            violations += 1
        if logp > 5:
            violations += 1
        if hbd > 5:
            violations += 1
        if hba > 10:
            violations += 1
        
        # Score: 1.0 for 0 violations, 0.0 for 4+ violations
        score = max(0.0, (4 - violations) / 4.0)
        
        return score
    
    def _get_info(self) -> Dict[str, Any]:
        """Return drug discovery metrics."""
        affinity = self._predict_affinity(self.state)
        druglikeness = self._compute_druglikeness(self.state)
        
        return {
            "predicted_affinity": affinity,
            "druglikeness_score": druglikeness,
            "molecular_weight": float(self.state[0] * 100),
            "logp": float(self.state[1]),
            "hbd": int(self.state[3]),
            "hba": int(self.state[4]),
            "smiles": self.smiles,
            "step": self.current_step,
        }


# Note: Full graph-based implementation would use:
# - RDKit for SMILES manipulation
# - Graph neural networks for state representation
# - Junction tree VAE or GraphINVENT for molecular generation
# This simplified version demonstrates the RL framework architecture
