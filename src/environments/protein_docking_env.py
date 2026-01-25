"""Protein-ligand docking environment for the Docking Optimizer Agent."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional, List


class ProteinDockingEnv(gym.Env):
    """
    Environment for protein-ligand docking optimization using RL.
    
    State: Ligand pose (position, orientation) + protein conformation features
    Action: Δpose adjustments (translation + rotation)
    Reward: Negative binding affinity (lower is better, targeting -58 kcal/mol)
    
    This is a simplified version that uses a scoring function approximation.
    Full implementation would integrate AutoDock Vina or similar tools.
    """
    
    def __init__(
        self,
        protein_pdb: str = None,
        ligand_smiles: str = None,
        state_dim: int = 10,
        action_dim: int = 6,  # 3D translation + 3D rotation
        max_steps: int = 100,
        target_affinity: float = -58.0,
        affinity_threshold: float = -45.0,
        protein_ensemble: Optional[List] = None,
    ):
        """
        Initialize docking environment.
        
        Args:
            protein_pdb: Path to protein PDB file (for PRODUCTION use)
            ligand_smiles: Ligand SMILES string (for PRODUCTION use)
            state_dim: Dimension of state (pose + features)
            action_dim: Action dimension (6 for rigid body)
            max_steps: Maximum optimization steps
            target_affinity: Target binding affinity (kcal/mol)
            affinity_threshold: Threshold for successful docking
            protein_ensemble: List of protein conformations (future use)
        """
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_steps = max_steps
        self.current_step = 0
        self.state = None
        
        self.target_affinity = target_affinity
        self.affinity_threshold = affinity_threshold
        self.protein_ensemble = protein_ensemble or []
        self.protein_pdb = protein_pdb
        self.ligand_smiles = ligand_smiles
        
        # Observation space: ligand pose + features
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(state_dim,),
            dtype=np.float32
        )
        
        # Production docking scorer (if protein provided OR ensemble provided)
        self.use_production_scoring = (protein_pdb is not None or protein_ensemble is not None) and (ligand_smiles is not None)
        
        if self.use_production_scoring:
            from src.utils.docking_utils import ProductionDockingScorer
            print(f"🔬 Initializing PRODUCTION docking with real physics...")
            
            # Use specific PDB or first conformer from ensemble
            initial_pdb = protein_pdb if protein_pdb else protein_ensemble[0]
            
            self.scorer = ProductionDockingScorer(initial_pdb)
            self.binding_site_center = self.scorer.get_binding_site_center((61, 95))  # NAC region
            print(f"   Binding site: residues 61-95 (NAC region)")
        else:
            print(f"⚠️  Using TOY docking (no protein/ensemble specified)")
            self.binding_site_center = np.zeros(3)
        
        # Ligand pose: [x, y, z, roll, pitch, yaw]
        self.pose_dim = 6
        
        # Action space: small adjustments to pose
        self.action_space = spaces.Box(
            low=-0.5,  # Max translation: 0.5 Å, rotation: 0.5 rad per step
            high=0.5,
            shape=(action_dim,),
            dtype=np.float32
        )
        
        # Current best affinity found
        self.best_affinity = -np.inf
        
    def _initialize_state(self, options: Optional[Dict] = None) -> np.ndarray:
        """
        Initialize ligand pose randomly in binding site vicinity.
        
        In full implementation, this would:
        - Select protein conformation from ensemble
        - Initialize ligand near binding site centroid
        - Extract protein features (electrostatics, hydrophobicity, etc.)
        """
        # If ensemble provided, randomly select conformer
        if len(self.protein_ensemble) > 0:
            self.current_conformer_idx = np.random.randint(0, len(self.protein_ensemble))
            self.current_protein_pdb = self.protein_ensemble[self.current_conformer_idx]
            
            # Update scorer with new conformation (if using production scoring)
            if self.use_production_scoring:
                from src.utils.docking_utils import ProductionDockingScorer
                self.scorer = ProductionDockingScorer(self.current_protein_pdb)
                self.binding_site_center = self.scorer.get_binding_site_center((61, 95))
        else:
            self.current_conformer_idx = 0
        
        state = np.zeros(self.state_dim, dtype=np.float32)
        
        # Random initial pose near binding site
        state[:3] = self.binding_site_center + np.random.randn(3) * 5.0  # Position (Angstroms)
        state[3:6] = np.random.rand(3) * 2 * np.pi  # Orientation (radians)
        
        # Protein features (simplified - would be computed from structure)
        if self.state_dim > 6:
            state[6:] = np.random.randn(self.state_dim - 6) * 0.5
        
        self.best_affinity = -np.inf
        
        return state

    def reset(self, seed=None, options=None):
        """Reset environment to initial state."""
        super().reset(seed=seed)
        np.random.seed(seed)
        
        self.current_step = 0
        self.episode_reward = 0.0
        self.state = self._initialize_state(options)
        
        return self.state.copy(), self._get_info()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Apply action and return new state, reward, done, info."""
        self.state = self._update_state(self.state, action)
        reward = self._compute_reward(self.state, action)
        self.episode_reward += reward
        self.current_step += 1
        
        terminated = self._is_terminal()
        truncated = self.current_step >= self.max_steps
        
        return self.state.copy(), float(reward), terminated, truncated, self._get_info()
    
    def _update_state(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Update ligand pose based on action."""
        new_state = state.copy()
        
        # Apply action to pose
        new_state[:self.action_dim] += action
        
        # Normalize angles to [-π, π]
        if self.action_dim >= 6:
            angles = new_state[3:6]
            new_state[3:6] = np.arctan2(np.sin(angles), np.cos(angles))
        
        return new_state
    
    def _compute_reward(self, state: np.ndarray, action: np.ndarray) -> float:
        """
        Compute reward based on binding affinity estimate.
        
        Uses PRODUCTION docking scorer if protein/ligand provided,
        otherwise falls back to toy scoring.
        """
        # Extract pose
        position = state[:3]
        orientation = state[3:6] if self.state_dim >= 6 else np.zeros(3)
        
        #  **PRODUCTION SCORING** if available
        if self.use_production_scoring:
            try:
                # Use REAL docking scorer
                scores = self.scorer.score_ligand(
                    self.ligand_smiles,
                    center=position + self.binding_site_center,  # Relative to binding site
                    box_size=20.0
                )
                affinity = scores['total_affinity']
                
                # Clip extreme values
                affinity = np.clip(affinity, -100.0, 0.0)
                
            except Exception as e:
                print(f"⚠️  Scoring error: {e}, using fallback")
                affinity = self._toy_scoring(position, orientation, state)
        else:
            # Toy scoring for testing
            affinity = self._toy_scoring(position, orientation, state)
        
        # Track best affinity
        if affinity > self.best_affinity:
            self.best_affinity = affinity
        
        # Reward is the affinity (negative energy)
        # Additional bonus for reaching threshold
        reward = affinity
        if affinity < self.affinity_threshold:  # Remember: more negative is better
            reward += 10.0
        
        return float(reward)
    
    def _toy_scoring(self, position, orientation, state) -> float:
        """Fallback toy scoring function"""
        distance_penalty = np.linalg.norm(position)
        orientation_score = -np.sum(np.abs(orientation - np.pi/4))
        
        feature_score = 0.0
        if self.state_dim > 6:
            features = state[6:]
            target_features = np.ones_like(features) * 0.5
            feature_score = -np.linalg.norm(features - target_features)
        
        raw_score = -distance_penalty + orientation_score * 0.5 + feature_score
        affinity = raw_score * 10.0
        return float(np.clip(affinity, -80.0, 0.0))

    def _is_terminal(self) -> bool:
        """Terminate if excellent affinity achieved."""
        current_affinity = self._estimate_current_affinity()
        return current_affinity < self.affinity_threshold
    
    def _estimate_current_affinity(self) -> float:
        """Estimate affinity for current state."""
        # Recompute using same logic as reward
        position = self.state[:3]
        distance_penalty = np.linalg.norm(position)
        orientation = self.state[3:6] if self.state_dim >= 6 else np.zeros(3)
        orientation_score = -np.sum(np.abs(orientation - np.pi/4))
        
        feature_score = 0.0
        if self.state_dim > 6:
            features = self.state[6:]
            target_features = np.ones_like(features) * 0.5
            feature_score = -np.linalg.norm(features - target_features)
        
        raw_score = -distance_penalty + orientation_score * 0.5 + feature_score
        affinity = raw_score * 10.0
        return float(np.clip(affinity, -80.0, 0.0))
    
    def _get_info(self) -> Dict[str, Any]:
        """Return docking-specific info."""
        current_affinity = self._estimate_current_affinity()
        
        return {
            "current_affinity": current_affinity,
            "best_affinity": self.best_affinity,
            "position": self.state[:3].tolist(),
            "rmsd": float(np.linalg.norm(self.state[:3])),  # Simplified RMSD
            "episode_reward": self.episode_reward,
            "step": self.current_step,
            "conformer_id": getattr(self, 'current_conformer_idx', 0),  # Track which conformer
        }


class ToyDockingEnv(gym.Env):
    """
    Ultra-simplified 2D docking environment for rapid testing.
    
    Ligand is a point in 2D space, binding site is at origin.
    Goal: Move ligand to origin.
    """
    
    def __init__(self, max_steps: int = 50):
        super().__init__()
        
        self.max_steps = max_steps
        self.current_step = 0
        
        # State: [x, y] position
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(2,), dtype=np.float32
        )
        
        # Action: [dx, dy] movement
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        
        self.state = None
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Random initial position
        self.state = np.random.uniform(-8.0, 8.0, size=2).astype(np.float32)
        self.current_step = 0
        
        return self.state.copy(), {}
    
    def step(self, action):
        # Update position
        self.state += action * 0.5
        self.state = np.clip(self.state, -10.0, 10.0)
        
        # Reward: negative distance to origin
        distance = np.linalg.norm(self.state)
        reward = -distance
        
        # Bonus for getting very close
        if distance < 0.5:
            reward += 10.0
        
        self.current_step += 1
        terminated = distance < 0.5
        truncated = self.current_step >= self.max_steps
        
        info = {"distance": float(distance)}
        
        return self.state.copy(), reward, terminated, truncated, info
