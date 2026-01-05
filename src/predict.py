"""
Prediction/Inference Module for Goal Placement Prediction.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import pandas as pd

from utils import (
    load_config, get_device, load_checkpoint, ZONE_NAMES,
    COMPETITION_TYPES, SHOT_TYPES, BODY_PARTS
)
from data_preprocessing import GoalDataPreprocessor
from model import create_model


class GoalPredictor:
    """Inference pipeline for goal placement prediction."""
    
    def __init__(
        self,
        model: nn.Module,
        preprocessor: GoalDataPreprocessor,
        device: torch.device,
        config: Dict
    ):
        self.model = model.to(device)
        self.model.eval()
        self.preprocessor = preprocessor
        self.device = device
        self.config = config
    
    @classmethod
    def load(
        cls,
        model_path: str,
        preprocessor_path: str,
        config_path: str = "config/config.yaml"
    ) -> 'GoalPredictor':
        """Load predictor from saved files."""
        
        config = load_config(config_path)
        device = get_device()
        
        # Load preprocessor
        preprocessor = GoalDataPreprocessor.load(preprocessor_path)
        
        # Create and load model
        model_config = config['model']
        
        # Infer input dim from preprocessor
        num_features = len(preprocessor.categorical_cols) + len(preprocessor.numerical_cols)
        
        model = create_model(
            model_type=model_config['type'],
            input_dim=num_features,
            num_classes=6,
            config=model_config.get(model_config['type'], {})
        )
        
        model, _, info = load_checkpoint(model, model_path, device=device)
        print(f"Model loaded from epoch {info['epoch']}")
        
        return cls(model, preprocessor, device, config)
    
    @torch.no_grad()
    def predict(self, features: Dict) -> Dict:
        """Predict goal zone from features."""
        
        # Convert to DataFrame
        df = pd.DataFrame([features])
        
        # Add missing columns with defaults
        df = self._fill_defaults(df)
        
        # Preprocess
        X, _ = self.preprocessor.transform(df)
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        # Predict
        output = self.model(X_tensor)
        probs = torch.softmax(output, dim=1).cpu().numpy()[0]
        pred_zone = int(output.argmax(dim=1).cpu().numpy()[0])
        
        # Format results
        result = {
            'predicted_zone': pred_zone,
            'predicted_zone_name': ZONE_NAMES[pred_zone],
            'confidence': float(probs[pred_zone]),
            'probabilities': {
                ZONE_NAMES[i]: float(probs[i]) for i in range(6)
            },
            'top_3_zones': self._get_top_k(probs, k=3)
        }
        
        return result
    
    def _fill_defaults(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill missing columns with default values."""
        
        defaults = {
            'player_id': 'ronaldo',
            'competition_type': 'league',
            'venue': 'home',
            'shot_type': 'open_play',
            'body_part': 'right_foot',
            'assist_type': 'through_ball',
            'opponent_strength': 'medium',
            'game_state': 'drawing',
            'period': 'second_half',
            'minute': 60,
            'score_diff': 0,
            'distance_zone': 2,
            'angle_score': 0.5,
            'goals_in_match': 0,
            'recent_form': 3,
            'season_goals': 15,
            'fatigue_score': 0.3,
            'zone': 0  # Dummy target
        }
        
        for col, default in defaults.items():
            if col not in df.columns:
                df[col] = default
        
        return df
    
    def _get_top_k(self, probs: np.ndarray, k: int = 3) -> List[Dict]:
        """Get top-k predictions."""
        top_indices = np.argsort(probs)[::-1][:k]
        return [
            {
                'zone': int(idx),
                'zone_name': ZONE_NAMES[idx],
                'probability': float(probs[idx])
            }
            for idx in top_indices
        ]
    
    def predict_batch(self, features_list: List[Dict]) -> List[Dict]:
        """Predict for multiple inputs."""
        return [self.predict(f) for f in features_list]
    
    def predict_scenario(
        self,
        player: str = "ronaldo",
        shot_type: str = "open_play",
        body_part: str = "right_foot",
        minute: int = 75,
        game_state: str = "drawing",
        competition: str = "champions_league",
        **kwargs
    ) -> Dict:
        """Predict for a specific scenario."""
        
        features = {
            'player_id': player.lower(),
            'shot_type': shot_type,
            'body_part': body_part,
            'minute': minute,
            'game_state': game_state,
            'competition_type': competition,
            **kwargs
        }
        
        return self.predict(features)


def create_demo_predictions():
    """Create demo predictions for various scenarios."""
    
    scenarios = [
        {
            'name': 'Ronaldo Penalty (Champions League Final)',
            'features': {
                'player_id': 'ronaldo',
                'shot_type': 'penalty',
                'body_part': 'right_foot',
                'minute': 89,
                'game_state': 'drawing',
                'competition_type': 'champions_league',
                'opponent_strength': 'top',
                'venue': 'neutral'
            }
        },
        {
            'name': 'Mbappe Counter Attack',
            'features': {
                'player_id': 'mbappe',
                'shot_type': 'open_play',
                'body_part': 'right_foot',
                'minute': 65,
                'game_state': 'winning',
                'competition_type': 'league',
                'assist_type': 'through_ball',
                'distance_zone': 1
            }
        },
        {
            'name': 'Ronaldo Free Kick',
            'features': {
                'player_id': 'ronaldo',
                'shot_type': 'free_kick',
                'body_part': 'right_foot',
                'minute': 45,
                'game_state': 'losing',
                'competition_type': 'league',
                'distance_zone': 3
            }
        },
        {
            'name': 'Ronaldo Header (Late Winner)',
            'features': {
                'player_id': 'ronaldo',
                'shot_type': 'header',
                'body_part': 'head',
                'minute': 92,
                'game_state': 'drawing',
                'competition_type': 'champions_league',
                'assist_type': 'cross'
            }
        },
        {
            'name': 'Mbappe Early Goal',
            'features': {
                'player_id': 'mbappe',
                'shot_type': 'open_play',
                'body_part': 'left_foot',
                'minute': 12,
                'game_state': 'drawing',
                'competition_type': 'cup',
                'assist_type': 'cutback'
            }
        }
    ]
    
    return scenarios


def visualize_goal_zones():
    """Print ASCII visualization of goal zones."""
    
    print("\n" + "="*50)
    print("GOAL ZONES REFERENCE")
    print("="*50)
    print("""
    ┌─────────────────────────────────────────────┐
    │                                             │
    │   TOP-LEFT (0)  │  TOP-CENTER (1)  │  TOP-RIGHT (2)   │
    │                 │                  │                  │
    ├─────────────────┼──────────────────┼──────────────────┤
    │                 │                  │                  │
    │  BOTTOM-LEFT(3) │ BOTTOM-CENTER(4) │ BOTTOM-RIGHT(5)  │
    │                 │                  │                  │
    └─────────────────────────────────────────────┘
                    ⚽ Goalkeeper View ⚽
    """)


def main():
    """Demo the prediction system."""
    
    visualize_goal_zones()
    
    print("\n" + "="*50)
    print("GOAL PLACEMENT PREDICTIONS")
    print("="*50)
    
    # Check if model exists
    model_path = Path("models/saved/checkpoint_epoch_1_best.pth")
    preprocessor_path = Path("data/processed/preprocessor")
    
    if not model_path.exists() or not preprocessor_path.exists():
        print("\nNote: No trained model found. Run the training pipeline first:")
        print("  1. python src/data_collection.py")
        print("  2. python src/data_preprocessing.py")
        print("  3. python src/train.py")
        print("\nShowing demo scenarios that would be predicted:\n")
        
        for scenario in create_demo_predictions():
            print(f"\n📊 Scenario: {scenario['name']}")
            print(f"   Features: {scenario['features']}")
            print("   [Prediction would appear here after training]")
        
        return
    
    # Load predictor
    predictor = GoalPredictor.load(
        model_path=str(model_path),
        preprocessor_path=str(preprocessor_path)
    )
    
    # Run predictions
    for scenario in create_demo_predictions():
        print(f"\n📊 Scenario: {scenario['name']}")
        result = predictor.predict(scenario['features'])
        
        print(f"   Predicted Zone: {result['predicted_zone_name']} ({result['confidence']:.1%} confidence)")
        print(f"   Top 3 predictions:")
        for i, pred in enumerate(result['top_3_zones'], 1):
            print(f"      {i}. {pred['zone_name']}: {pred['probability']:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Goal placement prediction")
    parser.add_argument("--model", type=str, help="Path to model checkpoint")
    parser.add_argument("--preprocessor", type=str, default="data/processed/preprocessor")
    parser.add_argument("--player", type=str, choices=["ronaldo", "mbappe"])
    parser.add_argument("--shot_type", type=str, choices=["open_play", "penalty", "free_kick", "header"])
    parser.add_argument("--demo", action="store_true", help="Run demo predictions")
    
    args = parser.parse_args()
    
    if args.demo or args.model is None:
        main()
    else:
        predictor = GoalPredictor.load(args.model, args.preprocessor)
        
        features = {}
        if args.player:
            features['player_id'] = args.player
        if args.shot_type:
            features['shot_type'] = args.shot_type
        
        result = predictor.predict(features)
        print(f"\nPrediction: {result['predicted_zone_name']}")
        print(f"Confidence: {result['confidence']:.1%}")
