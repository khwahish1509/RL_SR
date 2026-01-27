"""RL training infrastructure using Stable Baselines3."""

import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Union
import gymnasium as gym

try:
    from stable_baselines3 import PPO, SAC, DQN
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from stable_baselines3.common.callbacks import (
        CheckpointCallback,
        EvalCallback,
        CallbackList,
    )
    from stable_baselines3.common.monitor import Monitor
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False
    print("Warning: Stable Baselines3 not installed. RL training unavailable.")


class RLTrainer:
    """
    Unified trainer for RL agents across different environments.
    
    Supports PPO, SAC, DQN algorithms from Stable Baselines3.
    """
    
    def __init__(
        self,
        env: gym.Env,
        algorithm: str = "PPO",
        config: Optional[Dict[str, Any]] = None,
        log_dir: Optional[str] = None,
        checkpoint_dir: Optional[str] = None,
    ):
        """
        Initialize RL trainer.
        
        Args:
            env: Gymnasium environment
            algorithm: Algorithm name ("PPO", "SAC", "DQN")
            config: Training configuration
            log_dir: Directory for TensorBoard logs
            checkpoint_dir: Directory for model checkpoints
        """
        if not SB3_AVAILABLE:
            raise ImportError("Stable Baselines3 required for RL training")
        
        self.env = env
        self.algorithm_name = algorithm
        self.config = config or {}
        
        # Setup directories
        self.log_dir = Path(log_dir) if log_dir else Path("logs")
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else Path("checkpoints")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize algorithm
        self.model = self._create_model()
        
    def _create_model(self):
        """Create RL model based on algorithm choice."""
        algorithm_class = {
            "PPO": PPO,
            "SAC": SAC,
            "DQN": DQN,
        }.get(self.algorithm_name)
        
        if algorithm_class is None:
            raise ValueError(f"Unknown algorithm: {self.algorithm_name}")
        
        # Extract config parameters
        policy = self.config.get("policy", "MlpPolicy")
        learning_rate = self.config.get("learning_rate", 3e-4)
        verbose = self.config.get("verbose", 1)
        
        # Algorithm-specific parameters
        algo_kwargs = {}
        if self.algorithm_name == "PPO":
            algo_kwargs = {
                "n_steps": self.config.get("n_steps", 2048),
                "batch_size": self.config.get("batch_size", 64),
                "n_epochs": self.config.get("n_epochs", 10),
                "gamma": self.config.get("gamma", 0.99),
                "gae_lambda": self.config.get("gae_lambda", 0.95),
            }
        elif self.algorithm_name == "SAC":
            algo_kwargs = {
                "buffer_size": self.config.get("buffer_size", 100000),
                "learning_starts": self.config.get("learning_starts", 100),
                "batch_size": self.config.get("batch_size", 256),
                "tau": self.config.get("tau", 0.005),
                "gamma": self.config.get("gamma", 0.99),
            }
        
        model = algorithm_class(
            policy,
            self.env,
            learning_rate=learning_rate,
            verbose=verbose,
            tensorboard_log=str(self.log_dir),
            **algo_kwargs
        )
        
        return model
    
    def train(
        self,
        total_timesteps: int = 100000,
        checkpoint_freq: int = 10000,
        eval_freq: Optional[int] = None,
        eval_env: Optional[gym.Env] = None,
    ) -> "RLTrainer":
        """
        Train the RL agent.
        
        Args:
            total_timesteps: Total training timesteps
            checkpoint_freq: Checkpoint save frequency
            eval_freq: Evaluation frequency (optional)
            eval_env: Environment for evaluation (optional)
            
        Returns:
            self
        """
        callbacks = []
        
        # Checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=checkpoint_freq,
            save_path=str(self.checkpoint_dir),
            name_prefix=f"{self.algorithm_name}_model"
        )
        callbacks.append(checkpoint_callback)
        
        # Evaluation callback (optional)
        if eval_freq and eval_env:
            eval_callback = EvalCallback(
                eval_env,
                best_model_save_path=str(self.checkpoint_dir / "best_model"),
                log_path=str(self.log_dir / "eval"),
                eval_freq=eval_freq,
                deterministic=True,
                render=False,
            )
            callbacks.append(eval_callback)
        
        callback_list = CallbackList(callbacks)
        
        # Train
        print(f"\nTraining {self.algorithm_name} for {total_timesteps} timesteps...")
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback_list,
            progress_bar=False,  # Disable to avoid tqdm/rich dependency
        )
        
        print(f"Training complete!")
        
        return self
    
    def save(self, path: str):
        """Save trained model."""
        self.model.save(path)
        print(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load trained model."""
        algorithm_class = {
            "PPO": PPO,
            "SAC": SAC,
            "DQN": DQN,
        }.get(self.algorithm_name)
        
        self.model = algorithm_class.load(path, env=self.env)
        print(f"Model loaded from {path}")
    
    def evaluate(
        self,
        n_episodes: int = 10,
        deterministic: bool = True
    ) -> Dict[str, float]:
        """
        Evaluate trained agent.
        
        Args:
            n_episodes: Number of evaluation episodes
            deterministic: Use deterministic policy
            
        Returns:
            Dictionary with evaluation metrics
        """
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(n_episodes):
            obs, _ = self.env.reset()
            done = False
            episode_reward = 0.0
            episode_length = 0
            
            while not done:
                action, _ = self.model.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, _ = self.env.step(action)
                episode_reward += reward
                episode_length += 1
                done = terminated or truncated
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
        
        metrics = {
            "mean_reward": np.mean(episode_rewards),
            "std_reward": np.std(episode_rewards),
            "mean_length": np.mean(episode_lengths),
            "std_length": np.std(episode_lengths),
        }
        
        print(f"\nEvaluation over {n_episodes} episodes:")
        print(f"  Mean reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
        print(f"  Mean length: {metrics['mean_length']:.2f} ± {metrics['std_length']:.2f}")
        
        return metrics


def create_vectorized_env(env_fn, n_envs: int = 4, use_subproc: bool = False):
    """
    Create vectorized environment for parallel training.
    
    Args:
        env_fn: Function that creates environment
        n_envs: Number of parallel environments
        use_subproc: Use subprocesses (vs threads)
        
    Returns:
        Vectorized environment
    """
    if not SB3_AVAILABLE:
        raise ImportError("Stable Baselines3 required")
    
    def make_env(rank):
        def _init():
            env = env_fn()
            env = Monitor(env)
            env.reset(seed=42 + rank)
            return env
        return _init
    
    env_fns = [make_env(i) for i in range(n_envs)]
    
    if use_subproc and n_envs > 1:
        return SubprocVecEnv(env_fns)
    else:
        return DummyVecEnv(env_fns)


def quick_train(
    env: gym.Env,
    algorithm: str = "PPO",
    timesteps: int = 10000,
    **kwargs
) -> RLTrainer:
    """
    Convenience function for quick training.
    
    Args:
        env: Environment
        algorithm: Algorithm name
        timesteps: Training timesteps
        **kwargs: Additional config
        
    Returns:
        Trained RLTrainer
    """
    trainer = RLTrainer(env, algorithm=algorithm, config=kwargs)
    trainer.train(total_timesteps=timesteps)
    return trainer
