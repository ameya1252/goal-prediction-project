"""
Data Preprocessing Module for Goal Placement Prediction.

This module handles:
1. Data cleaning and validation
2. Feature encoding (categorical -> numerical)
3. Feature scaling and normalization
4. Train/validation/test splitting
5. Data augmentation strategies
"""

import os
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
import joblib

from utils import load_config, set_seed


class GoalDataPreprocessor:
    """Preprocess goal data for deep learning models."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.label_encoders = {}
        self.scalers = {}
        self.feature_columns = None
        self.target_column = 'zone'
        
        # Define categorical and numerical columns
        self.categorical_cols = [
            'player_id', 'competition_type', 'venue', 'shot_type',
            'body_part', 'assist_type', 'opponent_strength', 
            'game_state', 'period'
        ]
        
        self.numerical_cols = [
            'minute', 'score_diff', 'distance_zone', 'angle_score',
            'goals_in_match', 'recent_form', 'season_goals', 'fatigue_score'
        ]
        
    def fit(self, df: pd.DataFrame) -> 'GoalDataPreprocessor':
        """Fit preprocessor on training data."""
        
        # Fit label encoders for categorical columns
        for col in self.categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                le.fit(df[col].astype(str))
                self.label_encoders[col] = le
        
        # Fit scalers for numerical columns
        numerical_data = df[self.numerical_cols].values
        self.scalers['standard'] = StandardScaler().fit(numerical_data)
        self.scalers['minmax'] = MinMaxScaler().fit(numerical_data)
        
        # Store feature columns order
        self.feature_columns = self.categorical_cols + self.numerical_cols
        
        return self
    
    def transform(
        self, 
        df: pd.DataFrame, 
        scale_method: str = 'standard'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Transform data using fitted preprocessor."""
        
        df = df.copy()
        
        # Encode categorical columns
        categorical_encoded = []
        for col in self.categorical_cols:
            if col in df.columns:
                le = self.label_encoders[col]
                # Handle unseen categories
                df[col] = df[col].astype(str)
                encoded = np.zeros(len(df))
                mask = df[col].isin(le.classes_)
                encoded[mask] = le.transform(df.loc[mask, col])
                categorical_encoded.append(encoded.reshape(-1, 1))
        
        categorical_features = np.hstack(categorical_encoded) if categorical_encoded else np.array([])
        
        # Scale numerical columns
        numerical_data = df[self.numerical_cols].values
        scaler = self.scalers[scale_method]
        numerical_features = scaler.transform(numerical_data)
        
        # Combine features
        if len(categorical_encoded) > 0:
            X = np.hstack([categorical_features, numerical_features])
        else:
            X = numerical_features
        
        # Get target
        y = df[self.target_column].values if self.target_column in df.columns else None
        
        return X, y
    
    def fit_transform(
        self, 
        df: pd.DataFrame,
        scale_method: str = 'standard'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fit and transform in one step."""
        self.fit(df)
        return self.transform(df, scale_method)
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names in order."""
        return self.categorical_cols + self.numerical_cols
    
    def save(self, save_dir: str) -> None:
        """Save preprocessor state."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save label encoders
        for col, le in self.label_encoders.items():
            joblib.dump(le, save_path / f"label_encoder_{col}.joblib")
        
        # Save scalers
        for name, scaler in self.scalers.items():
            joblib.dump(scaler, save_path / f"scaler_{name}.joblib")
        
        # Save metadata
        metadata = {
            'categorical_cols': self.categorical_cols,
            'numerical_cols': self.numerical_cols,
            'feature_columns': self.feature_columns,
            'target_column': self.target_column
        }
        joblib.dump(metadata, save_path / "metadata.joblib")
        
        print(f"Preprocessor saved to {save_path}")
    
    @classmethod
    def load(cls, load_dir: str) -> 'GoalDataPreprocessor':
        """Load preprocessor state."""
        load_path = Path(load_dir)
        
        # Load metadata
        metadata = joblib.load(load_path / "metadata.joblib")
        
        # Create instance
        preprocessor = cls(config={})
        preprocessor.categorical_cols = metadata['categorical_cols']
        preprocessor.numerical_cols = metadata['numerical_cols']
        preprocessor.feature_columns = metadata['feature_columns']
        preprocessor.target_column = metadata['target_column']
        
        # Load label encoders
        for col in preprocessor.categorical_cols:
            le_path = load_path / f"label_encoder_{col}.joblib"
            if le_path.exists():
                preprocessor.label_encoders[col] = joblib.load(le_path)
        
        # Load scalers
        for name in ['standard', 'minmax']:
            scaler_path = load_path / f"scaler_{name}.joblib"
            if scaler_path.exists():
                preprocessor.scalers[name] = joblib.load(scaler_path)
        
        print(f"Preprocessor loaded from {load_path}")
        return preprocessor


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate raw data."""
    
    df = df.copy()
    
    # Remove duplicates
    initial_len = len(df)
    df = df.drop_duplicates(subset=['goal_id'])
    print(f"Removed {initial_len - len(df)} duplicate records")
    
    # Handle missing values
    for col in df.columns:
        if df[col].isnull().any():
            if df[col].dtype == 'object':
                df[col] = df[col].fillna('unknown')
            else:
                df[col] = df[col].fillna(df[col].median())
    
    # Validate zone values
    df = df[df['zone'].isin(range(6))]
    
    # Validate minute range
    df = df[(df['minute'] >= 1) & (df['minute'] <= 120)]
    
    # Validate score_diff range
    df = df[(df['score_diff'] >= -10) & (df['score_diff'] <= 10)]
    
    print(f"Final dataset size: {len(df)} records")
    
    return df


def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional temporal features from match_date."""
    
    df = df.copy()
    
    if 'match_date' in df.columns:
        df['match_date'] = pd.to_datetime(df['match_date'])
        df['month'] = df['match_date'].dt.month
        df['day_of_week'] = df['match_date'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Season phase (early, mid, late)
        def get_season_phase(month):
            if month in [8, 9, 10]:
                return 'early'
            elif month in [11, 12, 1, 2]:
                return 'mid'
            else:
                return 'late'
        
        df['season_phase'] = df['month'].apply(get_season_phase)
    
    return df


def split_data(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
    stratify: bool = True
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Split data into train, validation, and test sets."""
    
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    
    stratify_y = y if stratify else None
    
    # First split: train+val vs test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y,
        test_size=test_ratio,
        random_state=random_state,
        stratify=stratify_y
    )
    
    # Second split: train vs val
    val_size_adjusted = val_ratio / (train_ratio + val_ratio)
    stratify_trainval = y_trainval if stratify else None
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=stratify_trainval
    )
    
    splits = {
        'train': (X_train, y_train),
        'val': (X_val, y_val),
        'test': (X_test, y_test)
    }
    
    print(f"Data split sizes:")
    print(f"  Train: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
    print(f"  Val:   {len(X_val)} samples ({len(X_val)/len(X)*100:.1f}%)")
    print(f"  Test:  {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
    
    return splits


def create_kfold_splits(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Create K-fold cross-validation splits."""
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    splits = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        splits.append((X_train, y_train, X_val, y_val))
        print(f"Fold {fold + 1}: Train {len(train_idx)}, Val {len(val_idx)}")
    
    return splits


def is_likely_synthetic(df: pd.DataFrame) -> bool:
    """Heuristic to detect synthetic data generated by this project."""
    if 'goal_id' in df.columns:
        pattern = re.compile(r"^(ronaldo|mbappe)_\d+$")
        matches = df['goal_id'].astype(str).str.match(pattern)
        if matches.mean() > 0.5:
            return True
    return False


def preprocess_pipeline(
    input_path: str,
    output_dir: str,
    config: Optional[Dict] = None,
    allow_synthetic: bool = False
) -> Dict:
    """Full preprocessing pipeline."""
    
    config = config or load_config("config/config.yaml")
    set_seed(config['data']['random_seed'])
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print(f"Loading data from {input_path}...")
    df = pd.read_csv(input_path)
    print(f"Loaded {len(df)} records")

    if not allow_synthetic and is_likely_synthetic(df):
        raise ValueError(
            "Input data looks synthetic (goal_id pattern matches generated data). "
            "Replace it with real goal events or pass allow_synthetic=True to proceed intentionally."
        )
    
    # Clean data
    print("\nCleaning data...")
    df = clean_data(df)
    
    # Create temporal features
    print("\nCreating temporal features...")
    df = create_temporal_features(df)
    
    # Initialize preprocessor
    print("\nInitializing preprocessor...")
    preprocessor = GoalDataPreprocessor(config)
    
    # Fit and transform
    print("\nFitting and transforming features...")
    X, y = preprocessor.fit_transform(df)
    
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Split data
    print("\nSplitting data...")
    splits = split_data(
        X, y,
        train_ratio=config['data']['train_split'],
        val_ratio=config['data']['val_split'],
        test_ratio=config['data']['test_split'],
        random_state=config['data']['random_seed']
    )
    
    # Save preprocessor
    preprocessor.save(output_path / "preprocessor")
    
    # Save splits
    for split_name, (X_split, y_split) in splits.items():
        np.save(output_path / f"X_{split_name}.npy", X_split)
        np.save(output_path / f"y_{split_name}.npy", y_split)
    
    # Save processed DataFrame
    df.to_csv(output_path / "processed_data.csv", index=False)
    
    # Print class distribution
    print("\nClass distribution in training set:")
    unique, counts = np.unique(splits['train'][1], return_counts=True)
    for zone, count in zip(unique, counts):
        print(f"  Zone {zone}: {count} ({count/len(splits['train'][1])*100:.1f}%)")
    
    print(f"\nPreprocessed data saved to {output_path}")
    
    return {
        'splits': splits,
        'preprocessor': preprocessor,
        'feature_names': preprocessor.get_feature_names(),
        'num_features': X.shape[1],
        'num_classes': len(np.unique(y))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess goal data")
    parser.add_argument("--input", type=str, default="data/raw/all_goals.csv",
                        help="Input CSV file path")
    parser.add_argument("--output", type=str, default="data/processed",
                        help="Output directory")
    parser.add_argument("--config", type=str, default="config/config.yaml",
                        help="Config file path")
    parser.add_argument("--allow-synthetic", action="store_true",
                        help="Allow preprocessing synthetic data (bypasses real-data check)")
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    result = preprocess_pipeline(args.input, args.output, config, allow_synthetic=args.allow_synthetic)
    
    print("\n=== Preprocessing Complete ===")
    print(f"Number of features: {result['num_features']}")
    print(f"Number of classes: {result['num_classes']}")
    print(f"Feature names: {result['feature_names']}")
