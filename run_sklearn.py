#!/usr/bin/env python3
"""
Simplified Runner for Goal Placement Prediction (sklearn version).
Works without PyTorch - uses scikit-learn's MLPClassifier.

Usage:
    python run_sklearn.py                 # Run complete pipeline (expects real data)
    python run_sklearn.py --use-synthetic # Run with synthetic data generation
    python run_sklearn.py --quick         # Quick run with less data/epochs (synthetic only)
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    top_k_accuracy_score
)
import joblib

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.utils import load_config, set_seed, ZONE_NAMES
from src.data_collection import generate_dataset
from src.data_preprocessing import preprocess_pipeline
from src.model_sklearn import create_sklearn_model


def print_header(title: str):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60 + "\n")


def print_goal_zones():
    """Print ASCII visualization of goal zones."""
    print("""
    ┌─────────────────────────────────────────────────────────┐
    │                    GOALKEEPER VIEW                       │
    ├───────────────────┬───────────────────┬─────────────────┤
    │                   │                   │                 │
    │    TOP-LEFT (0)   │  TOP-CENTER (1)   │  TOP-RIGHT (2)  │
    │                   │                   │                 │
    ├───────────────────┼───────────────────┼─────────────────┤
    │                   │                   │                 │
    │  BOTTOM-LEFT (3)  │ BOTTOM-CENTER (4) │ BOTTOM-RIGHT(5) │
    │                   │                   │                 │
    └───────────────────┴───────────────────┴─────────────────┘
    """)


def get_raw_data_path(config: dict, override: str = None) -> Path:
    """Resolve the raw data CSV path."""
    raw_dir = Path(config['data']['raw_path'])
    raw_filename = override or config['data'].get('raw_file', 'all_goals.csv')
    return raw_dir / raw_filename


def run_pipeline(quick_mode: bool = False, use_synthetic: bool = False, raw_file_override: str = None):
    """Run the complete sklearn-based pipeline."""
    
    print("\n" + "⚽" * 25)
    print("  FOOTBALL GOAL PLACEMENT PREDICTION")
    print("  (sklearn version - no GPU required)")
    print("⚽" * 25)
    
    print_goal_zones()
    
    config = load_config("config/config.yaml")
    set_seed(config['data']['random_seed'])
    
    raw_data_path = get_raw_data_path(config, raw_file_override)
    raw_filename = raw_data_path.name
    data_source = "synthetic" if use_synthetic or quick_mode else config['data'].get('source', 'real')

    # Adjust for quick mode (synthetic only)
    if quick_mode:
        use_synthetic = True
        ronaldo_goals = min(config['data']['synthetic']['ronaldo_goals'], 300)
        mbappe_goals = min(config['data']['synthetic']['mbappe_goals'], 150)
        max_iter = 100
        print("\n🚀 Quick mode: Using reduced synthetic dataset and iterations")
    else:
        ronaldo_goals = config['data']['synthetic']['ronaldo_goals']
        mbappe_goals = config['data']['synthetic']['mbappe_goals']
        max_iter = 500
    
    # ============================================================
    # STEP 1: Data acquisition
    # ============================================================
    if data_source == "synthetic":
        print_header("STEP 1: GENERATING SYNTHETIC DATA")
        ronaldo_df, mbappe_df = generate_dataset(
            output_dir=config['data']['raw_path'],
            ronaldo_goals=ronaldo_goals,
            mbappe_goals=mbappe_goals,
            seed=config['data']['random_seed'],
            combined_filename=raw_filename
        )
        
        print(f"\n✅ Generated {len(ronaldo_df)} goals for Cristiano Ronaldo")
        print(f"✅ Generated {len(mbappe_df)} goals for Kylian Mbappé")
        
        # Show sample data
        print("\n📊 Sample data:")
        all_data = pd.concat([ronaldo_df, mbappe_df])
        print(all_data[['player_id', 'zone_name', 'shot_type', 'minute', 'competition_type']].head(10).to_string())
    else:
        print_header("STEP 1: USING REAL DATA")
        print(f"Using real data from {raw_data_path}")
        if not raw_data_path.exists():
            print("❌ Real data not found. Provide a CSV of real goal events or run with --use-synthetic.")
            return
    
    # ============================================================
    # STEP 2: Preprocess Data
    # ============================================================
    print_header("STEP 2: PREPROCESSING DATA")
    
    try:
        result = preprocess_pipeline(
            input_path=str(raw_data_path),
            output_dir=config['data']['processed_path'],
            config=config,
            allow_synthetic=(data_source == "synthetic")
        )
    except ValueError as exc:
        print(f"❌ {exc}")
        return
    
    print(f"\n✅ Created {result['num_features']} features")
    print(f"✅ Target: {result['num_classes']} goal zones")
    
    # ============================================================
    # STEP 3: Train Model
    # ============================================================
    print_header("STEP 3: TRAINING MODEL")
    
    # Load processed data
    X_train = np.load(Path(config['data']['processed_path']) / "X_train.npy")
    y_train = np.load(Path(config['data']['processed_path']) / "y_train.npy")
    X_val = np.load(Path(config['data']['processed_path']) / "X_val.npy")
    y_val = np.load(Path(config['data']['processed_path']) / "y_val.npy")
    X_test = np.load(Path(config['data']['processed_path']) / "X_test.npy")
    y_test = np.load(Path(config['data']['processed_path']) / "y_test.npy")
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Create and train model
    print("\n🏋️ Training Neural Network...")
    model = create_sklearn_model(
        model_type='mlp',
        config={'hidden_layers': [256, 128, 64], 'max_iter': max_iter},
        random_state=config['data']['random_seed']
    )
    
    model.fit(X_train, y_train)
    
    # Save model
    model_dir = Path("models/saved")
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(model_dir / "goal_placement_model.joblib"))
    print(f"\n✅ Model saved to {model_dir / 'goal_placement_model.joblib'}")
    
    # ============================================================
    # STEP 4: Evaluate Model
    # ============================================================
    print_header("STEP 4: EVALUATION RESULTS")
    
    # Predictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    labels = getattr(model.model, "classes_", None)
    if labels is None:
        labels = np.arange(y_proba.shape[1])
    
    def safe_top_k(k: int):
        if y_proba.shape[1] < k:
            return None
        return top_k_accuracy_score(y_test, y_proba, k=k, labels=labels)
    
    top2_acc = safe_top_k(2)
    top3_acc = safe_top_k(3)
    
    print(f"📈 Test Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
    if top2_acc is not None:
        print(f"📈 Top-2 Accuracy: {top2_acc:.4f} ({top2_acc*100:.1f}%)")
    else:
        print("📈 Top-2 Accuracy: skipped (only one class in probabilities)")
    if top3_acc is not None:
        print(f"📈 Top-3 Accuracy: {top3_acc:.4f} ({top3_acc*100:.1f}%)")
    else:
        print("📈 Top-3 Accuracy: skipped (fewer than 3 classes present)")
    
    print("\n--- Classification Report ---")
    zone_names = [ZONE_NAMES[i] for i in range(6)]
    print(classification_report(y_test, y_pred, target_names=zone_names, zero_division=0))
    
    print("--- Confusion Matrix ---")
    cm = confusion_matrix(y_test, y_pred)
    print(pd.DataFrame(cm, index=zone_names, columns=zone_names))
    
    # ============================================================
    # STEP 5: Demo Predictions
    # ============================================================
    print_header("STEP 5: SAMPLE PREDICTIONS")
    
    from src.data_preprocessing import GoalDataPreprocessor
    preprocessor = GoalDataPreprocessor.load(Path(config['data']['processed_path']) / "preprocessor")
    
    # Demo scenarios
    scenarios = [
        {
            'name': '🎯 Ronaldo Penalty (Champions League)',
            'player_id': 'ronaldo', 'shot_type': 'penalty', 'body_part': 'right_foot',
            'minute': 89, 'game_state': 'drawing', 'competition_type': 'champions_league',
            'venue': 'away', 'opponent_strength': 'top', 'period': 'second_half',
            'assist_type': 'none', 'score_diff': 0, 'distance_zone': 2, 'angle_score': 0.9,
            'goals_in_match': 1, 'recent_form': 5, 'season_goals': 25, 'fatigue_score': 0.4, 'zone': 0
        },
        {
            'name': '⚡ Mbappé Counter Attack',
            'player_id': 'mbappe', 'shot_type': 'open_play', 'body_part': 'right_foot',
            'minute': 65, 'game_state': 'winning', 'competition_type': 'league',
            'venue': 'home', 'opponent_strength': 'medium', 'period': 'second_half',
            'assist_type': 'through_ball', 'score_diff': 1, 'distance_zone': 1, 'angle_score': 0.6,
            'goals_in_match': 0, 'recent_form': 4, 'season_goals': 20, 'fatigue_score': 0.3, 'zone': 0
        },
        {
            'name': '🚀 Ronaldo Free Kick',
            'player_id': 'ronaldo', 'shot_type': 'free_kick', 'body_part': 'right_foot',
            'minute': 75, 'game_state': 'losing', 'competition_type': 'league',
            'venue': 'away', 'opponent_strength': 'strong', 'period': 'second_half',
            'assist_type': 'set_piece', 'score_diff': -1, 'distance_zone': 3, 'angle_score': 0.4,
            'goals_in_match': 0, 'recent_form': 3, 'season_goals': 18, 'fatigue_score': 0.5, 'zone': 0
        },
        {
            'name': '✈️ Ronaldo Header (90th minute)',
            'player_id': 'ronaldo', 'shot_type': 'header', 'body_part': 'head',
            'minute': 90, 'game_state': 'drawing', 'competition_type': 'champions_league',
            'venue': 'home', 'opponent_strength': 'top', 'period': 'second_half',
            'assist_type': 'cross', 'score_diff': 0, 'distance_zone': 1, 'angle_score': 0.7,
            'goals_in_match': 1, 'recent_form': 6, 'season_goals': 30, 'fatigue_score': 0.6, 'zone': 0
        },
    ]
    
    for scenario in scenarios:
        name = scenario.pop('name')
        df = pd.DataFrame([scenario])
        X, _ = preprocessor.transform(df)
        
        proba = model.predict_proba(X)[0]
        pred_zone = np.argmax(proba)
        
        print(f"\n{name}")
        print(f"   Predicted: {ZONE_NAMES[pred_zone]} ({proba[pred_zone]*100:.1f}% confidence)")
        
        # Top 3
        top3_idx = np.argsort(proba)[::-1][:3]
        print("   Top 3 predictions:")
        for i, idx in enumerate(top3_idx, 1):
            print(f"      {i}. {ZONE_NAMES[idx]}: {proba[idx]*100:.1f}%")
    
    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 60)
    print("  ✅ PIPELINE COMPLETE!")
    print("=" * 60)
    summary_lines = [
        "",
        "📁 Output files:",
        f"   - {raw_data_path}         : {'Synthetic' if data_source == 'synthetic' else 'Real'} goal data",
        "   - data/processed/                : Preprocessed features",
        "   - models/saved/goal_placement_model.joblib : Trained model",
        "",
        "📊 Results:",
        f"   - Test Accuracy: {accuracy*100:.1f}%",
        f"   - Top-2 Accuracy: {top2_acc*100:.1f}%" if top2_acc is not None else "   - Top-2 Accuracy: skipped",
        f"   - Top-3 Accuracy: {top3_acc*100:.1f}%" if top3_acc is not None else "   - Top-3 Accuracy: skipped",
        "",
        "🎮 To make new predictions, load the model:",
        "   from src.model_sklearn import GoalPlacementMLPSklearn",
        "   model = GoalPlacementMLPSklearn.load('models/saved/goal_placement_model.joblib')",
        "",
    ]
    print("\n".join(summary_lines))
    
    return {
        'accuracy': accuracy,
        'top2_accuracy': top2_acc,
        'top3_accuracy': top3_acc,
        'model_path': str(model_dir / "goal_placement_model.joblib")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Goal Placement Prediction (sklearn)")
    parser.add_argument("--quick", action="store_true", help="Quick mode with less data (uses synthetic data)")
    parser.add_argument("--use-synthetic", action="store_true", help="Generate and use synthetic data")
    parser.add_argument("--raw-file", type=str, help="Path to existing real data CSV")
    args = parser.parse_args()
    
    results = run_pipeline(
        quick_mode=args.quick,
        use_synthetic=args.use_synthetic,
        raw_file_override=args.raw_file
    )
