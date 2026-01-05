#!/usr/bin/env python3
"""
Main Runner Script for Goal Placement Prediction Project.

This script runs the complete pipeline:
1. Use real data placed in data/raw (default) or optionally generate synthetic data with --use-synthetic
2. Preprocess data
3. Train model
4. Evaluate model
5. Make predictions

Usage:
    python run_pipeline.py --all                 # Run complete pipeline (expects real data)
    python run_pipeline.py --all --use-synthetic # Run pipeline with synthetic data
    python run_pipeline.py --generate            # Only generate synthetic data
    python run_pipeline.py --preprocess          # Only preprocess
    python run_pipeline.py --train               # Only train
    python run_pipeline.py --evaluate            # Only evaluate
    python run_pipeline.py --predict             # Only predict
"""

import os
import sys
import argparse
from pathlib import Path
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.utils import load_config, set_seed, get_device
from src.data_collection import generate_dataset, create_sample_data
from src.data_preprocessing import preprocess_pipeline, is_likely_synthetic
from src.train import train_model
from src.evaluate import evaluate_model
from src.predict import main as predict_demo, visualize_goal_zones


def print_header(title: str):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60 + "\n")


def get_raw_data_path(config: dict, override: str = None) -> Path:
    """Resolve the raw data CSV path."""
    raw_dir = Path(config['data']['raw_path'])
    raw_filename = override or config['data'].get('raw_file', 'all_goals.csv')
    return raw_dir / raw_filename


def step_generate_data(config: dict, force: bool = False, combined_filename: str = None):
    """Step 1: Generate synthetic data (opt-in)."""
    if config['data'].get('source', 'real') == 'real' and not force:
        print_header("STEP 1: SKIPPING SYNTHETIC DATA")
        print("config.data.source is set to 'real'; skipping synthetic generation.")
        print("Use --use-synthetic to force synthetic data generation.")
        return None

    ronaldo_df, mbappe_df = generate_dataset(
        output_dir=config['data']['raw_path'],
        ronaldo_goals=config['data']['synthetic']['ronaldo_goals'],
        mbappe_goals=config['data']['synthetic']['mbappe_goals'],
        seed=config['data']['random_seed'],
        combined_filename=combined_filename or config['data'].get('raw_file', 'all_goals.csv')
    )
    
    print(f"\n✅ Generated {len(ronaldo_df)} goals for Ronaldo")
    print(f"✅ Generated {len(mbappe_df)} goals for Mbappe")
    print(f"✅ Data saved to {config['data']['raw_path']}/")


def step_preprocess_data(config: dict, raw_file: Path = None, allow_synthetic: bool = False):
    """Step 2: Preprocess data."""
    print_header("STEP 2: PREPROCESSING DATA")
    
    input_path = raw_file or get_raw_data_path(config)
    
    if not input_path.exists():
        print(f"❌ Raw data not found at {input_path}. Provide real data or run with --use-synthetic to generate sample data.")
        return False
    
    try:
        result = preprocess_pipeline(
            input_path=str(input_path),
            output_dir=config['data']['processed_path'],
            config=config,
            allow_synthetic=allow_synthetic
        )
    except ValueError as exc:
        print(f"❌ {exc}")
        return False
    
    print(f"\n✅ Preprocessed {result['num_features']} features")
    print(f"✅ {result['num_classes']} target classes (goal zones)")
    print(f"✅ Data saved to {config['data']['processed_path']}/")
    
    return True


def step_train_model(config: dict, allow_synthetic: bool = False):
    """Step 3: Train model."""
    print_header("STEP 3: TRAINING MODEL")
    
    processed_dir = Path(config['data']['processed_path'])
    if not (processed_dir / "X_train.npy").exists():
        print("❌ Processed data not found. Run with --preprocess first.")
        return None

    processed_csv = processed_dir / "processed_data.csv"
    if processed_csv.exists() and not allow_synthetic:
        try:
            df_sample = pd.read_csv(processed_csv, nrows=200)
            if is_likely_synthetic(df_sample):
                print("❌ Processed data appears synthetic. Provide real data or rerun preprocessing with --use-synthetic if intentional.")
                return None
        except Exception as exc:
            print(f"⚠️ Could not inspect processed data for synthetic patterns: {exc}")
    
    try:
        results = train_model("config/config.yaml", allow_synthetic=allow_synthetic)
    except ValueError as exc:
        print(f"❌ {exc}")
        return None
    
    print(f"\n✅ Training complete!")
    print(f"✅ Best validation accuracy: {results['best_val_acc']:.4f}")
    
    return results


def step_evaluate_model(config: dict):
    """Step 4: Evaluate model."""
    print_header("STEP 4: EVALUATING MODEL")
    
    # Find best model
    checkpoint_dir = Path("outputs")
    best_model = None
    
    for exp_dir in sorted(checkpoint_dir.glob("experiment_*"), reverse=True):
        checkpoint_path = exp_dir / "checkpoints"
        for ckpt in checkpoint_path.glob("*_best.pth"):
            best_model = ckpt
            break
        if best_model:
            break
    
    if best_model is None:
        print("❌ No trained model found. Run with --train first.")
        return None
    
    print(f"Using model: {best_model}")
    
    metrics = evaluate_model(
        model_path=str(best_model),
        config_path="config/config.yaml",
        data_split="test"
    )
    
    return metrics


def step_predict(config: dict):
    """Step 5: Make predictions."""
    print_header("STEP 5: PREDICTIONS")
    
    visualize_goal_zones()
    predict_demo()


def run_full_pipeline(use_synthetic: bool = False, raw_file_override: str = None):
    """Run the complete pipeline."""
    print("\n" + "🎯" * 20)
    print("  FOOTBALL GOAL PLACEMENT PREDICTION - FULL PIPELINE")
    print("🎯" * 20)
    
    config = load_config("config/config.yaml")
    set_seed(config['data']['random_seed'])
    
    print(f"\nDevice: {get_device()}")
    print(f"Players: Cristiano Ronaldo, Kylian Mbappe")
    print(f"Goal Zones: 6 (top-left, top-center, top-right, bottom-left, bottom-center, bottom-right)")
    
    raw_data_path = get_raw_data_path(config, raw_file_override)
    raw_filename = raw_data_path.name
    data_source = "synthetic" if use_synthetic else config['data'].get('source', 'real')

    # Step 1: Data acquisition
    if data_source == "synthetic":
        step_generate_data(config, force=True, combined_filename=raw_filename)
    else:
        print_header("STEP 1: USING REAL DATA")
        print(f"Expecting real goal data at {raw_data_path}")
        if not raw_data_path.exists():
            print("❌ Real data not found. Provide a CSV with real goal events (see README) or run with --use-synthetic.")
            return
    
    # Step 2: Preprocess
    if not step_preprocess_data(config, raw_file=raw_data_path, allow_synthetic=(data_source == "synthetic")):
        return
    
    # Step 3: Train
    results = step_train_model(config, allow_synthetic=(data_source == "synthetic"))
    if results is None:
        return
    
    # Step 4: Evaluate
    step_evaluate_model(config)
    
    # Step 5: Predict
    step_predict(config)
    
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE!")
    print("=" * 60)
    print("""
    📁 Project outputs:
       - data/raw/           : Raw goal data (real data recommended)
       - data/processed/     : Preprocessed features
       - outputs/experiment_*: Training results & checkpoints
       - models/saved/       : Best model checkpoints
    
    🚀 Next steps:
       - Replace data/raw/all_goals.csv with real goal events for your players
       - Modify config/config.yaml to tune hyperparameters
       - Add more players to the system
       - Try different model architectures (lstm, transformer)
    """)


def main():
    parser = argparse.ArgumentParser(
        description="Goal Placement Prediction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py --all          Run complete pipeline
  python run_pipeline.py --generate     Generate synthetic data only
  python run_pipeline.py --train        Train model only
  python run_pipeline.py --predict      Run predictions only
        """
    )
    
    parser.add_argument("--all", action="store_true", help="Run complete pipeline")
    parser.add_argument("--generate", action="store_true", help="Generate synthetic data")
    parser.add_argument("--preprocess", action="store_true", help="Preprocess data")
    parser.add_argument("--train", action="store_true", help="Train model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate model")
    parser.add_argument("--predict", action="store_true", help="Make predictions")
    parser.add_argument("--sample", action="store_true", help="Create small sample dataset")
    parser.add_argument("--use-synthetic", action="store_true", help="Use synthetic data generation instead of real data")
    parser.add_argument("--raw-file", type=str, help="Override path to real data CSV")
    
    args = parser.parse_args()
    
    # Default to --all if no args specified
    if not any([args.all, args.generate, args.preprocess, args.train, 
                args.evaluate, args.predict, args.sample]):
        args.all = True
    
    config = load_config("config/config.yaml")
    raw_data_path = get_raw_data_path(config, args.raw_file)
    use_synthetic = args.use_synthetic or config['data'].get('source', 'real') == 'synthetic'
    
    if args.all:
        run_full_pipeline(use_synthetic=use_synthetic, raw_file_override=args.raw_file)
    else:
        if args.sample:
            create_sample_data()
        if args.generate:
            step_generate_data(config, force=use_synthetic, combined_filename=raw_data_path.name)
        if args.preprocess:
            step_preprocess_data(config, raw_file=raw_data_path, allow_synthetic=use_synthetic)
        if args.train:
            step_train_model(config, allow_synthetic=use_synthetic)
        if args.evaluate:
            step_evaluate_model(config)
        if args.predict:
            step_predict(config)


if __name__ == "__main__":
    main()
