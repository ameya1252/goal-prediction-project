"""
PyTorch Dataset Classes for Goal Placement Prediction.

This module provides:
1. GoalDataset - Standard tabular dataset
2. GoalSequenceDataset - Sequential dataset for LSTM/Transformer
3. GoalDataModule - Data loading utilities
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from utils import load_config, calculate_class_weights


class GoalDataset(Dataset):
    """PyTorch Dataset for tabular goal data."""
    
    def __init__(
        self,
        X: Union[np.ndarray, torch.Tensor],
        y: Optional[Union[np.ndarray, torch.Tensor]] = None,
        player_ids: Optional[np.ndarray] = None
    ):
        """
        Initialize dataset.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            y: Target labels of shape (n_samples,)
            player_ids: Optional player identifiers
        """
        self.X = torch.FloatTensor(X) if isinstance(X, np.ndarray) else X
        self.y = torch.LongTensor(y) if y is not None and isinstance(y, np.ndarray) else y
        self.player_ids = player_ids
        
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx],
    
    @property
    def num_features(self) -> int:
        return self.X.shape[1]
    
    @property
    def num_classes(self) -> int:
        if self.y is not None:
            return len(torch.unique(self.y))
        return 6  # Default for goal zones


class GoalSequenceDataset(Dataset):
    """PyTorch Dataset for sequential goal data (for LSTM/Transformer)."""
    
    def __init__(
        self,
        sequences: Union[np.ndarray, torch.Tensor],
        targets: Optional[Union[np.ndarray, torch.Tensor]] = None,
        context_features: Optional[Union[np.ndarray, torch.Tensor]] = None
    ):
        """
        Initialize sequence dataset.
        
        Args:
            sequences: Sequence data of shape (n_samples, seq_length, n_features)
            targets: Target labels of shape (n_samples,)
            context_features: Additional context features of shape (n_samples, n_context)
        """
        self.sequences = torch.FloatTensor(sequences) if isinstance(sequences, np.ndarray) else sequences
        self.targets = torch.LongTensor(targets) if targets is not None and isinstance(targets, np.ndarray) else targets
        self.context = torch.FloatTensor(context_features) if context_features is not None and isinstance(context_features, np.ndarray) else context_features
        
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        seq = self.sequences[idx]
        
        if self.context is not None:
            seq = (seq, self.context[idx])
        
        if self.targets is not None:
            return seq, self.targets[idx]
        return seq,
    
    @property
    def sequence_length(self) -> int:
        return self.sequences.shape[1]
    
    @property
    def num_features(self) -> int:
        return self.sequences.shape[2]


class GoalDataModule:
    """Data module for managing train/val/test dataloaders."""
    
    def __init__(
        self,
        data_dir: str = "data/processed",
        batch_size: int = 64,
        num_workers: int = 0,
        use_weighted_sampling: bool = True
    ):
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.use_weighted_sampling = use_weighted_sampling
        
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.class_weights = None
        
    def setup(self) -> None:
        """Load and setup datasets."""
        
        # Load preprocessed data
        X_train = np.load(self.data_dir / "X_train.npy")
        y_train = np.load(self.data_dir / "y_train.npy")
        X_val = np.load(self.data_dir / "X_val.npy")
        y_val = np.load(self.data_dir / "y_val.npy")
        X_test = np.load(self.data_dir / "X_test.npy")
        y_test = np.load(self.data_dir / "y_test.npy")
        
        # Create datasets
        self.train_dataset = GoalDataset(X_train, y_train)
        self.val_dataset = GoalDataset(X_val, y_val)
        self.test_dataset = GoalDataset(X_test, y_test)
        
        # Calculate class weights
        self.class_weights = calculate_class_weights(y_train)
        
        print(f"Datasets loaded:")
        print(f"  Train: {len(self.train_dataset)} samples")
        print(f"  Val: {len(self.val_dataset)} samples")
        print(f"  Test: {len(self.test_dataset)} samples")
        print(f"  Features: {self.train_dataset.num_features}")
        
    def train_dataloader(self) -> DataLoader:
        """Get training dataloader with optional weighted sampling."""
        
        if self.use_weighted_sampling and self.train_dataset.y is not None:
            # Create sample weights for balanced batches
            sample_weights = self.class_weights[self.train_dataset.y]
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(self.train_dataset),
                replacement=True
            )
            return DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=True
            )
        
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def val_dataloader(self) -> DataLoader:
        """Get validation dataloader."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def test_dataloader(self) -> DataLoader:
        """Get test dataloader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    @property
    def num_features(self) -> int:
        return self.train_dataset.num_features
    
    @property
    def num_classes(self) -> int:
        return self.train_dataset.num_classes


def create_dataloaders_from_arrays(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
    batch_size: int = 64,
    use_weighted_sampling: bool = True
) -> Dict[str, DataLoader]:
    """Create dataloaders directly from numpy arrays."""
    
    train_dataset = GoalDataset(X_train, y_train)
    val_dataset = GoalDataset(X_val, y_val)
    
    loaders = {}
    
    # Training loader with optional weighted sampling
    if use_weighted_sampling:
        class_weights = calculate_class_weights(y_train)
        sample_weights = class_weights[y_train]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_dataset),
            replacement=True
        )
        loaders['train'] = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler
        )
    else:
        loaders['train'] = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
    
    loaders['val'] = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    if X_test is not None and y_test is not None:
        test_dataset = GoalDataset(X_test, y_test)
        loaders['test'] = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return loaders


if __name__ == "__main__":
    # Test dataset classes
    
    # Create dummy data
    n_samples = 1000
    n_features = 17
    n_classes = 6
    
    X = np.random.randn(n_samples, n_features).astype(np.float32)
    y = np.random.randint(0, n_classes, n_samples)
    
    # Test GoalDataset
    dataset = GoalDataset(X, y)
    print(f"Dataset size: {len(dataset)}")
    print(f"Num features: {dataset.num_features}")
    print(f"Sample shape: {dataset[0][0].shape}")
    
    # Test DataLoader
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    batch_X, batch_y = next(iter(loader))
    print(f"Batch X shape: {batch_X.shape}")
    print(f"Batch y shape: {batch_y.shape}")
    
    # Test sequence dataset
    n_seq = 500
    seq_len = 10
    seq_features = 5
    
    sequences = np.random.randn(n_seq, seq_len, seq_features).astype(np.float32)
    targets = np.random.randint(0, n_classes, n_seq)
    
    seq_dataset = GoalSequenceDataset(sequences, targets)
    print(f"\nSequence dataset size: {len(seq_dataset)}")
    print(f"Sequence length: {seq_dataset.sequence_length}")
    print(f"Sequence features: {seq_dataset.num_features}")
    
    seq_loader = DataLoader(seq_dataset, batch_size=32)
    seq_batch, seq_targets = next(iter(seq_loader))
    print(f"Sequence batch shape: {seq_batch.shape}")
