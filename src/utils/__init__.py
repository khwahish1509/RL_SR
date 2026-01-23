"""Utilities package initialization."""

from .protein_utils import (
    ProteinStructure,
    load_ensemble,
    calculate_contact_map,
    extract_disorder_annotations,
)
from .visualization import (
    plot_training_curves,
    plot_rmsd_distribution,
    plot_rmsf,
    plot_sr_equation_fit,
    plot_contact_map,
    plot_energy_landscape,
    create_trajectory_summary,
)
from .gemini_integration import GeminiAnalyzer, create_gemini_prompt_for_trajectory

try:
    from .ensemble_utils import load_ensemble as load_pdb_ensemble, create_simple_ensemble, get_ensemble_statistics
    ENSEMBLE_UTILS_AVAILABLE = True
except ImportError:
    ENSEMBLE_UTILS_AVAILABLE = False

__all__ = [
    "ProteinStructure",
    "load_ensemble",
    "calculate_contact_map",
    "extract_disorder_annotations",
    "plot_training_curves",
    "plot_rmsd_distribution",
    "plot_rmsf",
    "plot_sr_equation_fit",
    "plot_contact_map",
    "plot_energy_landscape",
    "create_trajectory_summary",
    "GeminiAnalyzer",
    "create_gemini_prompt_for_trajectory",
]

# Conditionally add ensemble utils
if ENSEMBLE_UTILS_AVAILABLE:
    __all__.extend(["load_pdb_ensemble", "create_simple_ensemble", "get_ensemble_statistics"])
