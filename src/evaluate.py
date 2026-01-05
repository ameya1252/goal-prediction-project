"""
Evaluation Module for Goal Placement Prediction.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, top_k_accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns

from utils import load_config, get_device, load_checkpoint, ZONE_NAMES
from dataset import GoalDataModule
from model import create_model


class ModelEvaluator:
    """Evaluate trained models."""
    
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
    
    @torch.no_grad()
    def predict(self, dataloader: DataLoader) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get predictions for a dataloader."""
        all_preds = []
        all_probs = []
        all_targets = []
        
        for data, target in dataloader:
            data = data.to(self.device)
            output = self.model(data)
            probs = torch.softmax(output, dim=1)
            preds = output.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(target.numpy())
        
        return np.array(all_preds), np.array(all_probs), np.array(all_targets)
    
    def evaluate(self, dataloader: DataLoader) -> Dict:
        """Comprehensive evaluation."""
        preds, probs, targets = self.predict(dataloader)
        
        metrics = {
            'accuracy': accuracy_score(targets, preds),
            'precision_macro': precision_score(targets, preds, average='macro', zero_division=0),
            'recall_macro': recall_score(targets, preds, average='macro', zero_division=0),
            'f1_macro': f1_score(targets, preds, average='macro', zero_division=0),
            'precision_weighted': precision_score(targets, preds, average='weighted', zero_division=0),
            'recall_weighted': recall_score(targets, preds, average='weighted', zero_division=0),
            'f1_weighted': f1_score(targets, preds, average='weighted', zero_division=0),
        }
        
        # Top-k accuracy
        for k in [2, 3]:
            if probs.shape[1] >= k:
                metrics[f'top_{k}_accuracy'] = top_k_accuracy_score(targets, probs, k=k)
        
        # Per-class metrics
        for cls in range(6):
            mask = targets == cls
            if mask.sum() > 0:
                metrics[f'accuracy_zone_{cls}'] = (preds[mask] == cls).mean()
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(targets, preds)
        
        return metrics
    
    def print_report(self, dataloader: DataLoader) -> None:
        """Print detailed evaluation report."""
        preds, probs, targets = self.predict(dataloader)
        
        print("\n" + "="*60)
        print("EVALUATION REPORT")
        print("="*60)
        
        print("\n--- Classification Report ---")
        zone_names = [ZONE_NAMES[i] for i in range(6)]
        print(classification_report(targets, preds, target_names=zone_names, zero_division=0))
        
        print("\n--- Confusion Matrix ---")
        cm = confusion_matrix(targets, preds)
        print(cm)
        
        print("\n--- Top-K Accuracy ---")
        print(f"Top-1: {accuracy_score(targets, preds):.4f}")
        for k in [2, 3]:
            print(f"Top-{k}: {top_k_accuracy_score(targets, probs, k=k):.4f}")
    
    def plot_confusion_matrix(
        self, 
        dataloader: DataLoader, 
        save_path: Optional[str] = None
    ) -> None:
        """Plot confusion matrix."""
        preds, _, targets = self.predict(dataloader)
        cm = confusion_matrix(targets, preds)
        
        plt.figure(figsize=(10, 8))
        zone_names = [ZONE_NAMES[i] for i in range(6)]
        
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=zone_names, yticklabels=zone_names
        )
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title('Confusion Matrix - Goal Zone Prediction')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150)
            print(f"Confusion matrix saved to {save_path}")
        plt.show()
    
    def plot_zone_distribution(
        self, 
        dataloader: DataLoader, 
        save_path: Optional[str] = None
    ) -> None:
        """Plot actual vs predicted zone distribution."""
        preds, _, targets = self.predict(dataloader)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        zone_names = [ZONE_NAMES[i] for i in range(6)]
        
        # Actual distribution
        unique, counts = np.unique(targets, return_counts=True)
        axes[0].bar(zone_names, [counts[list(unique).index(i)] if i in unique else 0 for i in range(6)])
        axes[0].set_title('Actual Zone Distribution')
        axes[0].set_ylabel('Count')
        axes[0].tick_params(axis='x', rotation=45)
        
        # Predicted distribution
        unique, counts = np.unique(preds, return_counts=True)
        axes[1].bar(zone_names, [counts[list(unique).index(i)] if i in unique else 0 for i in range(6)])
        axes[1].set_title('Predicted Zone Distribution')
        axes[1].set_ylabel('Count')
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150)
        plt.show()


def evaluate_model(
    model_path: str,
    config_path: str = "config/config.yaml",
    data_split: str = "test"
) -> Dict:
    """Evaluate a trained model."""
    
    config = load_config(config_path)
    device = get_device()
    
    # Load data
    data_module = GoalDataModule(data_dir=config['data']['processed_path'])
    data_module.setup()
    
    if data_split == "test":
        dataloader = data_module.test_dataloader()
    elif data_split == "val":
        dataloader = data_module.val_dataloader()
    else:
        dataloader = data_module.train_dataloader()
    
    # Create and load model
    model_config = config['model']
    model = create_model(
        model_type=model_config['type'],
        input_dim=data_module.num_features,
        num_classes=data_module.num_classes,
        config=model_config.get(model_config['type'], {})
    )
    
    model, _, info = load_checkpoint(model, model_path, device=device)
    print(f"Loaded model from epoch {info['epoch']}")
    
    # Evaluate
    evaluator = ModelEvaluator(model, device)
    metrics = evaluator.evaluate(dataloader)
    evaluator.print_report(dataloader)
    
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate goal placement model")
    parser.add_argument("--model", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--plot", action="store_true", help="Generate plots")
    
    args = parser.parse_args()
    metrics = evaluate_model(args.model, args.config, args.split)
