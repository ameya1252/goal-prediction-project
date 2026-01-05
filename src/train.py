"""
Training Pipeline for Goal Placement Prediction.
"""

import os
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional, Tuple
import pandas as pd

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from utils import (
    load_config, set_seed, get_device, setup_logging,
    save_checkpoint, EarlyStopping, AverageMeter, 
    calculate_class_weights, format_metrics
)
from dataset import GoalDataset, GoalDataModule
from model import create_model, count_parameters
from data_preprocessing import is_likely_synthetic


class Trainer:
    """Training pipeline for goal placement models."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: Dict,
        device: torch.device,
        experiment_dir: Optional[Path] = None
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Setup experiment directory
        if experiment_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_dir = Path("outputs") / f"experiment_{timestamp}"
        self.experiment_dir = Path(experiment_dir)
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        (self.experiment_dir / "checkpoints").mkdir(exist_ok=True)
        
        # Loss function with class weights
        train_labels = []
        for _, labels in train_loader:
            train_labels.extend(labels.numpy())
        class_weights = calculate_class_weights(np.array(train_labels))
        self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        # Scheduler
        scheduler_config = config['training']['scheduler']
        if scheduler_config['type'] == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config['training']['epochs']
            )
        elif scheduler_config['type'] == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=scheduler_config['step_size'],
                gamma=scheduler_config['gamma']
            )
        else:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                patience=scheduler_config['patience'],
                factor=scheduler_config['gamma']
            )
        
        # Early stopping
        es_config = config['training']['early_stopping']
        self.early_stopping = EarlyStopping(
            patience=es_config['patience'],
            min_delta=es_config['min_delta']
        )
        
        # Tensorboard
        self.writer = SummaryWriter(self.experiment_dir / "tensorboard")
        
        # Tracking
        self.best_val_acc = 0.0
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        loss_meter = AverageMeter()
        acc_meter = AverageMeter()
        
        pbar = tqdm(self.train_loader, desc="Training")
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Metrics
            pred = output.argmax(dim=1)
            acc = (pred == target).float().mean().item()
            
            loss_meter.update(loss.item(), data.size(0))
            acc_meter.update(acc, data.size(0))
            
            pbar.set_postfix({'loss': f'{loss_meter.avg:.4f}', 'acc': f'{acc_meter.avg:.4f}'})
        
        return loss_meter.avg, acc_meter.avg
    
    @torch.no_grad()
    def validate(self) -> Tuple[float, float, Dict]:
        """Validate the model."""
        self.model.eval()
        loss_meter = AverageMeter()
        
        all_preds = []
        all_targets = []
        
        for data, target in self.val_loader:
            data, target = data.to(self.device), target.to(self.device)
            
            output = self.model(data)
            loss = self.criterion(output, target)
            
            pred = output.argmax(dim=1)
            
            loss_meter.update(loss.item(), data.size(0))
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)
        
        # Calculate metrics
        accuracy = (all_preds == all_targets).mean()
        
        # Per-class accuracy
        per_class_acc = {}
        for cls in range(6):
            mask = all_targets == cls
            if mask.sum() > 0:
                per_class_acc[f'class_{cls}_acc'] = (all_preds[mask] == cls).mean()
        
        metrics = {'accuracy': accuracy, **per_class_acc}
        
        return loss_meter.avg, accuracy, metrics
    
    def train(self, num_epochs: Optional[int] = None) -> Dict:
        """Full training loop."""
        num_epochs = num_epochs or self.config['training']['epochs']
        
        print(f"\n{'='*60}")
        print(f"Starting training for {num_epochs} epochs")
        print(f"Model parameters: {count_parameters(self.model):,}")
        print(f"Device: {self.device}")
        print(f"Experiment dir: {self.experiment_dir}")
        print(f"{'='*60}\n")
        
        for epoch in range(1, num_epochs + 1):
            print(f"\nEpoch {epoch}/{num_epochs}")
            print("-" * 40)
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc, val_metrics = self.validate()
            
            # Update scheduler
            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step()
            
            # Log
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            self.writer.add_scalars('Loss', {'train': train_loss, 'val': val_loss}, epoch)
            self.writer.add_scalars('Accuracy', {'train': train_acc, 'val': val_acc}, epoch)
            self.writer.add_scalar('LR', self.optimizer.param_groups[0]['lr'], epoch)
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            
            # Save checkpoint
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                print(f"*** New best model! ***")
            
            save_checkpoint(
                self.model, self.optimizer, epoch, val_loss, val_metrics,
                str(self.experiment_dir / "checkpoints" / f"checkpoint_epoch_{epoch}.pth"),
                is_best=is_best
            )
            
            # Early stopping
            if self.early_stopping(val_loss):
                print(f"\nEarly stopping triggered at epoch {epoch}")
                break
        
        self.writer.close()
        
        # Save final results
        results = {
            'best_val_acc': self.best_val_acc,
            'final_train_loss': self.history['train_loss'][-1],
            'final_val_loss': self.history['val_loss'][-1],
            'epochs_trained': len(self.history['train_loss']),
            'history': self.history
        }
        
        torch.save(results, self.experiment_dir / "training_results.pt")
        
        print(f"\n{'='*60}")
        print(f"Training complete!")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")
        print(f"Results saved to: {self.experiment_dir}")
        print(f"{'='*60}")
        
        return results


def train_model(config_path: str = "config/config.yaml", allow_synthetic: bool = False) -> Dict:
    """Main training function."""
    
    # Load config
    config = load_config(config_path)
    set_seed(config['data']['random_seed'])
    device = get_device()
    
    print(f"Using device: {device}")
    
    # Setup data
    processed_dir = Path(config['data']['processed_path'])
    processed_csv = processed_dir / "processed_data.csv"
    if processed_csv.exists() and not allow_synthetic:
        df_sample = pd.read_csv(processed_csv, nrows=200)
        if is_likely_synthetic(df_sample):
            raise ValueError(
                "Processed data appears synthetic. Re-run preprocessing on real data or "
                "set allow_synthetic=True if this is intentional."
            )

    data_module = GoalDataModule(
        data_dir=config['data']['processed_path'],
        batch_size=config['training']['batch_size'],
        use_weighted_sampling=config['class_weights']['auto']
    )
    data_module.setup()
    
    # Create model
    model_config = config['model']
    model = create_model(
        model_type=model_config['type'],
        input_dim=data_module.num_features,
        num_classes=data_module.num_classes,
        config=model_config.get(model_config['type'], {})
    )
    
    # Train
    trainer = Trainer(
        model=model,
        train_loader=data_module.train_dataloader(),
        val_loader=data_module.val_dataloader(),
        config=config,
        device=device
    )
    
    results = trainer.train()
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train goal placement model")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--allow-synthetic", action="store_true",
                        help="Train on synthetic data (otherwise training aborts if data looks synthetic)")
    args = parser.parse_args()
    
    results = train_model(args.config, allow_synthetic=args.allow_synthetic)
