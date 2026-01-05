"""
Utility functions for the Goal Placement Prediction project.
Works with or without PyTorch installed.
"""

import os
import random
import yaml
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple

import numpy as np

# Optional torch import
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: Dict[str, Any], save_path: str) -> None:
    """Save configuration to YAML file."""
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device():
    """Get the best available device."""
    if not TORCH_AVAILABLE:
        return "cpu"
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def setup_logging(log_dir: str = "outputs/logs", level: str = "INFO", 
                  experiment_name: Optional[str] = None) -> logging.Logger:
    """Setup logging configuration."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = experiment_name or "experiment"
    log_file = Path(log_dir) / f"{exp_name}_{timestamp}.log"
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()]
    )
    return logging.getLogger(__name__)


def create_experiment_dir(base_dir: str = "outputs") -> Path:
    """Create a unique experiment directory with timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = Path(base_dir) / f"experiment_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "checkpoints").mkdir(exist_ok=True)
    (exp_dir / "plots").mkdir(exist_ok=True)
    (exp_dir / "predictions").mkdir(exist_ok=True)
    return exp_dir


class EarlyStopping:
    """Early stopping handler."""
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# Goal zone mappings
ZONE_NAMES = {
    0: "top_left",
    1: "top_center", 
    2: "top_right",
    3: "bottom_left",
    4: "bottom_center",
    5: "bottom_right"
}
ZONE_IDS = {v: k for k, v in ZONE_NAMES.items()}


def zone_to_name(zone_id: int) -> str:
    return ZONE_NAMES.get(zone_id, "unknown")

def name_to_zone(zone_name: str) -> int:
    return ZONE_IDS.get(zone_name.lower(), -1)


# Mappings
COMPETITION_TYPES = {'league': 0, 'champions_league': 1, 'europa_league': 2, 
                     'cup': 3, 'international': 4, 'friendly': 5}
SHOT_TYPES = {'open_play': 0, 'penalty': 1, 'free_kick': 2, 'header': 3, 'volley': 4}
BODY_PARTS = {'right_foot': 0, 'left_foot': 1, 'head': 2}


def encode_categorical(value: str, mapping: Dict[str, int]) -> int:
    return mapping.get(value.lower(), -1)

def decode_categorical(index: int, mapping: Dict[str, int]) -> str:
    reverse_mapping = {v: k for k, v in mapping.items()}
    return reverse_mapping.get(index, "unknown")

def calculate_class_weights(labels: np.ndarray, num_classes: int = 6):
    """Calculate class weights for imbalanced data."""
    class_counts = np.bincount(labels.astype(int), minlength=num_classes)
    total = len(labels)
    weights = total / (num_classes * class_counts + 1e-6)
    weights = weights / weights.sum() * num_classes
    if TORCH_AVAILABLE:
        return torch.FloatTensor(weights)
    return weights

def format_metrics(metrics: Dict[str, float], precision: int = 4) -> str:
    return " | ".join([f"{k}: {v:.{precision}f}" for k, v in metrics.items()])


if __name__ == "__main__":
    config = load_config("config/config.yaml")
    print("Config loaded successfully!")
    print(f"Players: {[p['name'] for p in config['players']]}")
    set_seed(42)
    print(f"Device: {get_device()}")
    print(f"PyTorch available: {TORCH_AVAILABLE}")
