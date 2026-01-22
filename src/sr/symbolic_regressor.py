"""Symbolic regression module using PySR for equation discovery."""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Callable
from pathlib import Path

try:
    from pysr import PySRRegressor
    PYSR_AVAILABLE = True
except (ImportError, Exception) as e:
    # PySR not available or Julia issues - use fallback
    PYSR_AVAILABLE = False
    print(f"Note: PySR not available ({type(e).__name__}), using SimplifiedSymbolicRegressor")



class SymbolicRegressor:
    """
    Wrapper for PySR to fit interpretable equations from RL data.
    
    Discovers mathematical relationships between protein features and
    target properties (affinity, energy, etc.)
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize symbolic regressor.
        
        Args:
            config: PySR configuration dictionary
        """
        if not PYSR_AVAILABLE:
            raise ImportError("PySR required for symbolic regression")
        
        # Default configuration
        self.config = {
            "population_size": 30,
            "niterations": 40,
            "binary_operators": ["+", "-", "*", "/"],
            "unary_operators": ["exp", "log", "sin", "cos"],
            "complexity_of_operators": {
                "+": 1, "-": 1, "*": 2, "/": 2,
                "exp": 3, "log": 3, "sin": 3, "cos": 3
            },
            "parsimony": 0.01,
            "maxsize": 20,
            "verbosity": 1,
            "progress": True,
        }
        
        if config:
            self.config.update(config)
        
        self.model = None
        self.best_equation = None
        self.r2_score = None
        
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        **kwargs
    ) -> "SymbolicRegressor":
        """
        Fit symbolic regression model.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target values (n_samples,)
            feature_names: Names for features
            **kwargs: Additional PySR arguments
            
        Returns:
            self
        """
        # Merge config with kwargs
        pysr_kwargs = {**self.config, **kwargs}
        
        # Initialize model
        self.model = PySRRegressor(**pysr_kwargs)
        
        # Fit
        self.model.fit(X, y, variable_names=feature_names)
        
        # Store best equation
        self.best_equation = self.model.get_best()
        
        # Calculate R² score
        y_pred = self.model.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        self.r2_score = 1 - (ss_res / ss_tot)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using fitted model."""
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return self.model.predict(X)
    
    def get_equation_string(self, precision: int = 3) -> str:
        """Get string representation of best equation."""
        if self.best_equation is None:
            return "No equation fitted"
        
        return str(self.best_equation["equation"])
    
    def get_equation_callable(self) -> Optional[Callable]:
        """Get callable function for best equation."""
        if self.model is None:
            return None
        
        # Return lambda that uses model.predict
        return lambda X: self.model.predict(X)
    
    def get_pareto_front(self) -> pd.DataFrame:
        """Get Pareto front of equations (accuracy vs complexity)."""
        if self.model is None:
            raise ValueError("Model not fitted")
        
        return self.model.equations_
    
    def save(self, path: str):
        """Save model to file."""
        if self.model is None:
            raise ValueError("Model not fitted")
        
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save equations table
        self.model.equations_.to_csv(path, index=False)
        
        # Also save best equation separately
        with open(path.replace(".csv", "_best.txt"), "w") as f:
            f.write(f"R² = {self.r2_score:.4f}\n")
            f.write(f"Equation: {self.get_equation_string()}\n")
    
    def load(self, path: str):
        """Load model from file (note: limited functionality)."""
        # PySR doesn't have full serialization yet
        # This loads the equations table
        equations_df = pd.read_csv(path)
        print(f"Loaded equations from {path}")
        print(equations_df)


def fit_affinity_equation(
    features: np.ndarray,
    affinities: np.ndarray,
    feature_names: List[str],
    config: Optional[Dict] = None
) -> SymbolicRegressor:
    """
    Convenience function to fit binding affinity equation.
    
    Args:
        features: Feature matrix (poses/conformations)
        affinities: Binding affinities (kcal/mol)
        feature_names: Feature names
        config: SR configuration
        
    Returns:
        Fitted SymbolicRegressor
    """
    sr = SymbolicRegressor(config=config)
    sr.fit(features, affinities, feature_names=feature_names)
    
    print(f"\nFitted Affinity Equation (R² = {sr.r2_score:.4f}):")
    print(sr.get_equation_string())
    
    return sr


def fit_energy_landscape(
    conformational_features: np.ndarray,
    energies: np.ndarray,
    feature_names: List[str],
    config: Optional[Dict] = None
) -> SymbolicRegressor:
    """
    Fit free energy landscape equation.
    
    Args:
        conformational_features: Structural features (dihedrals, RMSD, etc.)
        energies: Free energies (kJ/mol)
        feature_names: Feature names
        config: SR configuration
        
    Returns:
        Fitted SymbolicRegressor
    """
    sr = SymbolicRegressor(config=config)
    sr.fit(conformational_features, energies, feature_names=feature_names)
    
    print(f"\nFitted Energy Landscape (R² = {sr.r2_score:.4f}):")
    print(sr.get_equation_string())
    
    return sr


class SimplifiedSymbolicRegressor:
    """
    Simplified SR for testing when PySR not available.
    
    Uses polynomial regression as placeholder.
    """
    
    def __init__(self, degree: int = 2):
        from sklearn.preprocessing import PolynomialFeatures
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import Pipeline
        
        self.degree = degree
        self.model = Pipeline([
            ('poly', PolynomialFeatures(degree=degree)),
            ('linear', LinearRegression())
        ])
        self.r2_score = None
    
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs):
        from sklearn.metrics import r2_score
        
        self.model.fit(X, y)
        y_pred = self.model.predict(X)
        self.r2_score = r2_score(y, y_pred)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
    
    def get_equation_string(self) -> str:
        return f"Polynomial(degree={self.degree})"
    
    def get_equation_callable(self) -> Callable:
        return lambda X: self.model.predict(X)
