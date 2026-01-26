"""
Celery Worker for Drug Discovery Pipeline
Integrates existing pipeline with FastAPI backend
"""

from celery import Celery, Task
import sys
from pathlib import Path
import json
import asyncio
from datetime import datetime
import traceback

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Import existing pipeline components
from src.environments.protein_docking_env import ProteinDockingEnv
from src.agents.rl_trainer import RLTrainer
from src.sr import SimplifiedSymbolicRegressor
from src.utils.ensemble_utils import load_ensemble
from src.visualization.docking_viz import generate_all_docking_figures
from src.analysis.idp_metrics import analyze_idp_ensemble

import numpy as np

# Initialize Celery
celery_app = Celery(
    'drug_discovery',
    broker='redis://localhost:6379/0',
    backend='redis://localhost:6379/0'
)

celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
)


class ProgressCallback:
    """Callback to report RL training progress"""
    
    def __init__(self, task_instance):
        self.task = task_instance
        self.total_timesteps = 0
        self.current_timesteps = 0
        
    def __call__(self, locals_dict, globals_dict):
        """Called during training"""
        # Update progress
        self.current_timesteps = locals_dict.get('self').num_timesteps
        progress = int((self.current_timesteps / self.total_timesteps) * 30)  # RL is 30% of total
        
        self.task.update_state(
            state='PROGRESS',
            meta={
                'current_step': 'RL Training',
                'progress_percent': 40 + progress,  # IDP analysis is first 40%
                'substep': f'Iteration {self.current_timesteps}/{self.total_timesteps}',
                'timesteps': self.current_timesteps,
                'total_timesteps': self.total_timesteps
            }
        )
        
        return True  # Continue training


@celery_app.task(bind=True, name='run_docking_pipeline')
def run_docking_pipeline(self, job_config: dict):
    """
    Execute the complete drug discovery pipeline
    
    Args:
        job_config: Configuration dictionary containing:
            - protein_id: Protein identifier
            - ligand_smiles: SMILES string
            - ligand_name: Ligand name
            - rl_timesteps: Training timesteps
            - binding_site_start: Start residue
            - binding_site_end: End residue
            - sr_degree: Polynomial degree
    """
    
    try:
        # Extract configuration
        protein_id = job_config['protein_id']
        ligand_smiles = job_config['ligand_smiles']
        ligand_name = job_config.get('ligand_name', 'unknown')
        rl_timesteps = job_config.get('rl_timesteps', 20480)
        sr_degree = job_config.get('sr_degree', 3)
        
        # Alpha-synuclein sequence
        alpha_syn_sequence = """MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTK
EQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQ
DYEPEA""".replace("\n", "").replace(" ", "")
        
        # ========================================================================
        # STEP 1: Load Data (10%)
        # ========================================================================
        self.update_state(
            state='PROGRESS',
            meta={
                'current_step': 'Loading Data',
                'progress_percent': 5,
                'substep': 'Loading protein ensemble'
            }
        )
        
        ensemble_dir = project_root / "data/raw/ped/ensemble"
        
        # MEMORY FIX: Don't load all paths at once, just get the directory
        try:
            ensemble_paths = load_ensemble(str(ensemble_dir))
            print(f"Loaded {len(ensemble_paths)} conformations")
        except Exception as e:
            print(f"Warning: Could not load full ensemble: {e}")
            # Fallback: use first 10 conformations only for testing
            ensemble_paths = list(ensemble_dir.glob("conformer_*.pdb"))[:10]
            print(f"Using reduced ensemble: {len(ensemble_paths)} conformations")
        
        self.update_state(
            state='PROGRESS',
            meta={
                'current_step': 'Loading Data',
                'progress_percent': 10,
                'substep': f'Loaded {len(ensemble_paths)} conformations'
            }
        )
        
        # ========================================================================
        # STEP 2: IDP Characterization (40%)
        # ========================================================================
        self.update_state(
            state='PROGRESS',
            meta={
                'current_step': 'IDP Characterization',
                'progress_percent': 15,
                'substep': 'Analyzing protein flexibility'
            }
        )
        
        idp_results = analyze_idp_ensemble(
            ensemble_dir=str(ensemble_dir),
            sequence=alpha_syn_sequence,
            output_dir=str(project_root / "results/figures")
        )
        
        self.update_state(
            state='PROGRESS',
            meta={
                'current_step': 'IDP Characterization',
                'progress_percent': 40,
                'substep': f'RMSF: {idp_results["mean_rmsf"]:.2f} Å',
                'idp_metrics': {
                    'mean_rmsf': float(idp_results['mean_rmsf']),
                    'mean_rg': float(idp_results['mean_rg']),
                    'std_rg': float(idp_results['std_rg'])
                }
            }
        )
        
        # ========================================================================
        # STEP 3: RL Training (70%)
        # ========================================================================
        self.update_state(
            state='PROGRESS',
            meta={
                'current_step': 'RL Training',
                'progress_percent': 45,
                'substep': 'Creating environment'
            }
        )
        
        env = ProteinDockingEnv(
            protein_ensemble=ensemble_paths,
            ligand_smiles=ligand_smiles,
        )
        
        trainer = RLTrainer(env, algorithm="PPO")
        
        # Create progress callback
        progress_cb = ProgressCallback(self)
        progress_cb.total_timesteps = rl_timesteps
        
        # Train (this is the long part - ~15 minutes)
        trainer.train(total_timesteps=rl_timesteps)
        
        self.update_state(
            state='PROGRESS',
            meta={
                'current_step': 'Data Collection',
                'progress_percent': 75,
                'substep': 'Collecting docking poses'
            }
        )
        
        # ========================================================================
        # STEP 4: Collect Data (80%)
        # ========================================================================
        states = []
        rewards = []
        conformer_ids = []
        positions = []
        
        n_episodes = 100
        
        for episode in range(n_episodes):
            obs, info = env.reset()
            action, _ = trainer.model.predict(obs, deterministic=False)
            next_obs, reward, done, _, info = env.step(action)
            
            states.append(obs)
            rewards.append(reward)
            conformer_ids.append(info.get('conformer_id', 0))
            positions.append(obs[:3])
        
        states = np.array(states)
        rewards = np.array(rewards)
        conformer_ids = np.array(conformer_ids)
        positions = np.array(positions)
        
        # Find best result
        best_idx = rewards.argmin()
        best_reward = float(rewards[best_idx])
        best_position = positions[best_idx].tolist()
        best_conformer = int(conformer_ids[best_idx])
        unique_conformers = len(set(conformer_ids))
        
        self.update_state(
            state='PROGRESS',
            meta={
                'current_step': 'Data Collection',
                'progress_percent': 80,
                'substep': f'Best: {best_reward:.2f} kcal/mol',
                'best_affinity': best_reward,
                'conformers_sampled': unique_conformers
            }
        )
        
        # ========================================================================
        # STEP 5: Symbolic Regression (90%)
        # ========================================================================
        self.update_state(
            state='PROGRESS',
            meta={
                'current_step': 'Symbolic Regression',
                'progress_percent': 85,
                'substep': 'Extracting features'
            }
        )
        
        # Calculate features
        features = []
        for i, state in enumerate(states):
            x, y, z = state[0], state[1], state[2]
            distance = np.linalg.norm([x, y, z])
            
            features.append([
                x, y, z,
                distance,
                distance**2,
                conformer_ids[i],
            ])
        
        features = np.array(features)
        feature_names = ['x', 'y', 'z', 'distance', 'distance²', 'conformer_id']
        
        sr = SimplifiedSymbolicRegressor(degree=sr_degree)
        sr.fit(features, rewards)
        
        r2_score = float(sr.r2_score)
        predictions = sr.predict(features)
        
        # Extract equation coefficients
        linear_model = sr.model.named_steps['linear']
        coefs = linear_model.coef_
        intercept = float(linear_model.intercept_)
        
        # Build equation string
        equation_parts = [f"{intercept:.2f}"]
        for i in range(min(6, len(coefs))):
            if abs(coefs[i]) > 0.01:
                sign = "+" if coefs[i] > 0 else "-"
                equation_parts.append(f"{sign} {abs(coefs[i]):.2f}*{feature_names[i]}")
        equation_str = " ".join(equation_parts) + " + ..."
        
        self.update_state(
            state='PROGRESS',
            meta={
                'current_step': 'Symbolic Regression',
                'progress_percent': 90,
                'substep': f'R² = {r2_score:.4f}',
                'r2_score': r2_score,
                'equation': equation_str
            }
        )
        
        # ========================================================================
        # STEP 6: Generate Figures (95%)
        # ========================================================================
        self.update_state(
            state='PROGRESS',
            meta={
                'current_step': 'Generating Visualizations',
                'progress_percent': 92,
                'substep': 'Creating publication figures'
            }
        )
        
        viz_protein = ensemble_paths[0]
        
        generate_all_docking_figures(
            protein_pdb=str(viz_protein),
            ligand_smiles=ligand_smiles,
            best_position=best_position,
            best_affinity=best_reward,
            ensemble_dir=str(ensemble_dir),
            sampled_conformers=conformer_ids.tolist(),
            output_dir=str(project_root / "results/figures")
        )
        
        # Create SR plot
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1 = axes[0]
        ax1.scatter(rewards, predictions, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
        min_val = min(rewards.min(), predictions.min())
        max_val = max(rewards.max(), predictions.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
        ax1.set_xlabel('Actual Affinity (kcal/mol)', fontweight='bold', fontsize=12)
        ax1.set_ylabel('Predicted Affinity (kcal/mol)', fontweight='bold', fontsize=12)
        ax1.set_title(f'Symbolic Regression (R² = {r2_score:.4f})', fontweight='bold', fontsize=14)
        ax1.legend(frameon=True)
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')
        
        ax2 = axes[1]
        residuals = rewards - predictions
        ax2.scatter(predictions, residuals, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
        ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax2.set_xlabel('Predicted Affinity (kcal/mol)', fontweight='bold', fontsize=12)
        ax2.set_ylabel('Residual (kcal/mol)', fontweight='bold', fontsize=12)
        ax2.set_title('Residual Analysis', fontweight='bold', fontsize=14)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(str(project_root / 'results/figures/symbolic_regression.png'), 
                    dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        # ========================================================================
        # STEP 7: Save Results (100%)
        # ========================================================================
        self.update_state(
            state='PROGRESS',
            meta={
                'current_step': 'Saving Results',
                'progress_percent': 98,
                'substep': 'Exporting data'
            }
        )
        
        results_data = {
            'metadata': {
                'date': datetime.now().isoformat(),
                'ligand': ligand_name,
                'smiles': ligand_smiles,
                'n_conformers': len(ensemble_paths),
                'n_episodes': n_episodes,
                'rl_timesteps': rl_timesteps,
            },
            'idp_metrics': {
                'mean_rmsf': float(idp_results['mean_rmsf']),
                'mean_rg': float(idp_results['mean_rg']),
                'std_rg': float(idp_results['std_rg']),
            },
            'ensemble_sampling': {
                'unique_conformers_sampled': int(unique_conformers),
                'total_conformers': len(ensemble_paths),
                'coverage_percent': float(100*unique_conformers/len(ensemble_paths)),
            },
            'docking_results': {
                'best_affinity_kcal_mol': best_reward,
                'best_position': best_position,
                'best_conformer': best_conformer,
                'mean_affinity': float(rewards.mean()),
                'std_affinity': float(rewards.std()),
            },
            'symbolic_regression': {
                'r2_score': r2_score,
                'degree': sr_degree,
                'features': feature_names,
                'equation': equation_str,
                'variance_explained_percent': float(100*r2_score),
            }
        }
        
        results_file = project_root / "results/data/research_results.json"
        results_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(results_file, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        # Return final results
        return {
            'status': 'completed',
            'results': results_data,
            'figures': [
                'results/figures/protein_structure.png',
                'results/figures/docking_pose.png',
                'results/figures/ensemble_sampling.png',
                'results/figures/idp_metrics.png',
                'results/figures/symbolic_regression.png'
            ]
        }
        
    except Exception as e:
        # Handle errors
        error_msg = str(e)
        stack_trace = traceback.format_exc()
        
        self.update_state(
            state='FAILURE',
            meta={
                'error': error_msg,
                'traceback': stack_trace
            }
        )
        
        raise


if __name__ == '__main__':
    # Start Celery worker
    celery_app.start()
