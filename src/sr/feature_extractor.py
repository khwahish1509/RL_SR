"""Feature extraction for symbolic regression input."""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


class FeatureExtractor:
    """Extract features from protein structures and molecular data for SR."""
    
    def __init__(self):
        pass
    
    def extract_docking_features(
        self,
        poses: np.ndarray,
        protein_features: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Extract features from docking poses for affinity prediction.
        
        Args:
            poses: Array of ligand poses (n_poses, 6) [x,y,z,roll,pitch,yaw]
            protein_features: Optional protein descriptors
            
        Returns:
            Feature matrix, feature names
        """
        n_poses = poses.shape[0]
        features = []
        feature_names = []
        
        # Pose-based features
        # 1. Distance from binding site center (assumed at origin)
        distances = np.linalg.norm(poses[:, :3], axis=1, keepdims=True)
        features.append(distances)
        feature_names.append("distance")
        
        # 2. Orientation features
        orientations = poses[:, 3:6]
        features.append(orientations)
        feature_names.extend(["roll", "pitch", "yaw"])
        
        # 3. Derived features
        # Distance squared (energy-like term)
        features.append(distances ** 2)
        feature_names.append("distance_sq")
        
        # Angular features
        for i, angle_name in enumerate(["roll", "pitch", "yaw"]):
            features.append(np.cos(orientations[:, i:i+1]))
            feature_names.append(f"cos_{angle_name}")
        
        # Combine
        feature_matrix = np.hstack(features)
        
        # Add protein features if provided
        if protein_features is not None:
            # Broadcast protein features to match poses
            if protein_features.ndim == 1:
                protein_features = np.tile(protein_features, (n_poses, 1))
            
            feature_matrix = np.hstack([feature_matrix, protein_features])
            feature_names.extend([f"protein_{i}" for i in range(protein_features.shape[1])])
        
        return feature_matrix, feature_names
    
    def extract_conformational_features(
        self,
        states: np.ndarray,
        state_labels: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Extract features from conformational states.
        
        Args:
            states: Conformational state vectors (n_states, state_dim)
            state_labels: Optional labels for state dimensions
            
        Returns:
            Feature matrix, feature names
        """
        features = []
        feature_names = []
        
        # Use raw state features
        features.append(states)
        
        if state_labels:
            feature_names.extend(state_labels)
        else:
            feature_names.extend([f"state_{i}" for i in range(states.shape[1])])
        
        # Add derived features
        # Conformational compactness (norm of state vector)
        compactness = np.linalg.norm(states, axis=1, keepdims=True)
        features.append(compactness)
        feature_names.append("compactness")
        
        # State variance (measure of disorder)
        variance = np.var(states, axis=1, keepdims=True)
        features.append(variance)
        feature_names.append("variance")
        
        feature_matrix = np.hstack(features)
        
        return feature_matrix, feature_names
    
    def extract_molecular_descriptors(
        self,
        smiles_list: Optional[List[str]] = None,
        descriptor_arrays: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Extract molecular descriptors for drug molecules.
        
        Args:
            smiles_list: List of SMILES strings
            descriptor_arrays: Pre-computed descriptor arrays
            
        Returns:
            Feature matrix, feature names
        """
        if descriptor_arrays is not None:
            # Use provided descriptors
            feature_names = [
                "MW", "LogP", "TPSA", "HBD", "HBA",
                "RotBonds", "Rings", "Charge", "Aromatic", "Complexity"
            ]
            return descriptor_arrays, feature_names[:descriptor_arrays.shape[1]]
        
        if smiles_list is None:
            raise ValueError("Must provide either smiles_list or descriptor_arrays")
        
        if not RDKIT_AVAILABLE:
            raise ImportError("RDKit required for SMILES processing")
        
        # Compute descriptors from SMILES
        descriptors = []
        
        for smiles in smiles_list:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                # Invalid SMILES - use zeros
                descriptors.append([0.0] * 10)
                continue
            
            desc = [
                Descriptors.MolWt(mol),
                Crippen.MolLogP(mol),
                Descriptors.TPSA(mol),
                Descriptors.NumHDonors(mol),
                Descriptors.NumHAcceptors(mol),
                Descriptors.NumRotatableBonds(mol),
                Descriptors.RingCount(mol),
                Chem.GetFormalCharge(mol),
                Descriptors.NumAromaticRings(mol),
                Descriptors.BertzCT(mol),  # Complexity
            ]
            descriptors.append(desc)
        
        feature_matrix = np.array(descriptors)
        feature_names = [
            "MW", "LogP", "TPSA", "HBD", "HBA",
            "RotBonds", "Rings", "Charge", "Aromatic", "Complexity"
        ]
        
        return feature_matrix, feature_names
    
    def extract_interaction_features(
        self,
        protein_coords: np.ndarray,
        ligand_coords: np.ndarray,
        distance_cutoff: float = 5.0
    ) -> Dict[str, float]:
        """
        Extract protein-ligand interaction features.
        
        Args:
            protein_coords: Protein atom coordinates
            ligand_coords: Ligand atom coordinates
            distance_cutoff: Distance for contact counting (Angstroms)
            
        Returns:
            Dictionary of interaction features
        """
        # Contact count
        from scipy.spatial.distance import cdist
        
        distances = cdist(protein_coords, ligand_coords)
        n_contacts = np.sum(distances < distance_cutoff)
        
        # Minimum distance
        min_distance = np.min(distances)
        
        # Average distance of closest contacts
        close_distances = distances[distances < distance_cutoff]
        avg_contact_dist = np.mean(close_distances) if len(close_distances) > 0 else distance_cutoff
        
        features = {
            "n_contacts": float(n_contacts),
            "min_distance": float(min_distance),
            "avg_contact_distance": float(avg_contact_dist),
        }
        
        return features


def create_training_dataset(
    features: np.ndarray,
    targets: np.ndarray,
    feature_names: List[str],
    train_fraction: float = 0.8,
    shuffle: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Create train/test split for SR.
    
    Args:
        features: Feature matrix
        targets: Target values
        feature_names: Feature names
        train_fraction: Fraction for training
        shuffle: Whether to shuffle data
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    n_samples = features.shape[0]
    n_train = int(n_samples * train_fraction)
    
    indices = np.arange(n_samples)
    if shuffle:
        np.random.shuffle(indices)
    
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]
    
    X_train = features[train_idx]
    X_test = features[test_idx]
    y_train = targets[train_idx]
    y_test = targets[test_idx]
    
    return X_train, X_test, y_train, y_test
