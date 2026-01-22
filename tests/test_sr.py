"""Unit tests for symbolic regression module."""

import pytest
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sr import SimplifiedSymbolicRegressor, FeatureExtractor, create_training_dataset


class TestSimplifiedSymbolicRegressor:
    """Tests for SimplifiedSymbolicRegressor (always available)."""
    
    def test_fit_linear_equation(self):
        """Test fitting a simple linear equation y = 2x + 3."""
        sr = SimplifiedSymbolicRegressor(degree=2)
        
        # Generate data
        X = np.random.rand(100, 1) * 10
        y = 2 * X[:, 0] + 3 + np.random.randn(100) * 0.1
        
        sr.fit(X, y)
        
        # Should achieve high R²
        assert sr.r2_score > 0.9
    
    def test_predict(self):
        sr = SimplifiedSymbolicRegressor(degree=2)
        
        X_train = np.random.rand(100, 2)
        y_train = X_train[:, 0] + X_train[:, 1]
        
        sr.fit(X_train, y_train)
        
        X_test = np.random.rand(20, 2)
        y_pred = sr.predict(X_test)
        
        assert y_pred.shape == (20,)
    
    def test_equation_string(self):
        sr = SimplifiedSymbolicRegressor(degree=2)
        
        X = np.random.rand(50, 1)
        y = X[:, 0] ** 2
        
        sr.fit(X, y)
        equation = sr.get_equation_string()
        
        assert "Polynomial" in equation


class TestFeatureExtractor:
    """Tests for FeatureExtractor."""
    
    def test_extract_docking_features(self):
        extractor = FeatureExtractor()
        
        # Create dummy poses
        poses = np.random.rand(10, 6)  # 10 poses, 6 dims
        
        features, names = extractor.extract_docking_features(poses)
        
        assert features.shape[0] == 10
        assert len(names) == features.shape[1]
        assert "distance" in names
    
    def test_extract_conformational_features(self):
        extractor = FeatureExtractor()
        
        states = np.random.rand(20, 50)  # 20 states, 50 dims
        
        features, names = extractor.extract_conformational_features(states)
        
        assert features.shape[0] == 20
        assert len(names) == features.shape[1]
        assert "compactness" in names
    
    def test_extract_molecular_descriptors_from_arrays(self):
        extractor = FeatureExtractor()
        
        # Pre-computed descriptors
        descriptors = np.random.rand(15, 10)
        
        features, names = extractor.extract_molecular_descriptors(
            descriptor_arrays=descriptors
        )
        
        assert features.shape == (15, 10)
        assert "MW" in names


class TestTrainingDataset:
    """Tests for dataset creation."""
    
    def test_create_training_dataset(self):
        features = np.random.rand(100, 5)
        targets = np.random.rand(100)
        names = ["f1", "f2", "f3", "f4", "f5"]
        
        X_train, X_test, y_train, y_test = create_training_dataset(
            features, targets, names, train_fraction=0.8, shuffle=True
        )
        
        assert X_train.shape[0] == 80
        assert X_test.shape[0] == 20
        assert y_train.shape[0] == 80
        assert y_test.shape[0] == 20
    
    def test_no_shuffle(self):
        features = np.arange(100).reshape(100, 1)
        targets = np.arange(100)
        names = ["f1"]
        
        X_train, X_test, _, _ = create_training_dataset(
            features, targets, names, train_fraction=0.8, shuffle=False
        )
        
        # First 80 should be in training
        assert X_train[0, 0] == 0
        assert X_train[-1, 0] == 79
        assert X_test[0, 0] == 80


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
