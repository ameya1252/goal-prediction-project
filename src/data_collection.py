"""
Data Collection Module for Goal Placement Prediction.

This module handles:
1. Synthetic data generation based on known player statistics
2. Data schema definition
3. Integration points for real data sources (when available)

Note: Real goal placement data is difficult to obtain programmatically.
This module generates realistic synthetic data based on known player characteristics.
"""

import os
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import random

import numpy as np
import pandas as pd

from utils import load_config, set_seed, ZONE_NAMES


# Player-specific goal distribution patterns (based on general knowledge)
# These represent the probability of scoring in each zone
PLAYER_ZONE_DISTRIBUTIONS = {
    "ronaldo": {
        # Ronaldo is known for powerful shots to corners, especially bottom corners
        # and headers to top corners
        "open_play": [0.12, 0.08, 0.15, 0.18, 0.25, 0.22],  # More to bottom right (strong foot side)
        "penalty": [0.05, 0.05, 0.25, 0.20, 0.15, 0.30],    # Strong placement to corners
        "free_kick": [0.20, 0.15, 0.25, 0.10, 0.15, 0.15],  # Top corners specialty
        "header": [0.22, 0.18, 0.20, 0.15, 0.12, 0.13],     # Headers often to top
    },
    "mbappe": {
        # Mbappe is known for pace and finishing, often low shots
        "open_play": [0.08, 0.10, 0.12, 0.22, 0.28, 0.20],  # Low finishes common
        "penalty": [0.05, 0.05, 0.20, 0.22, 0.18, 0.30],    # Confident placement
        "free_kick": [0.15, 0.18, 0.22, 0.12, 0.18, 0.15],  # Less free kicks in career
        "header": [0.18, 0.20, 0.18, 0.15, 0.15, 0.14],     # Fewer headers
    }
}

# Shot type distribution per player
PLAYER_SHOT_TYPE_DISTRIBUTION = {
    "ronaldo": {
        "open_play": 0.55,
        "penalty": 0.18,
        "free_kick": 0.12,
        "header": 0.15
    },
    "mbappe": {
        "open_play": 0.70,
        "penalty": 0.15,
        "free_kick": 0.05,
        "header": 0.10
    }
}

# Competition distributions
COMPETITION_DISTRIBUTION = {
    "ronaldo": {
        "league": 0.50,
        "champions_league": 0.25,
        "cup": 0.12,
        "international": 0.10,
        "europa_league": 0.02,
        "friendly": 0.01
    },
    "mbappe": {
        "league": 0.55,
        "champions_league": 0.20,
        "cup": 0.12,
        "international": 0.10,
        "europa_league": 0.02,
        "friendly": 0.01
    }
}


class SyntheticDataGenerator:
    """Generate synthetic goal data based on player characteristics."""
    
    def __init__(self, config: Dict, seed: int = 42):
        self.config = config
        self.seed = seed
        set_seed(seed)
        
    def generate_player_data(
        self, 
        player_id: str, 
        num_goals: int,
        start_year: int = 2015,
        end_year: int = 2024
    ) -> pd.DataFrame:
        """Generate synthetic goal data for a specific player."""
        
        if player_id not in PLAYER_ZONE_DISTRIBUTIONS:
            raise ValueError(f"Unknown player: {player_id}")
        
        data = []
        
        for goal_idx in range(num_goals):
            # Generate shot type
            shot_type = self._sample_shot_type(player_id)
            
            # Generate goal zone based on shot type and player
            zone = self._sample_zone(player_id, shot_type)
            
            # Generate match context
            match_context = self._generate_match_context(player_id, start_year, end_year)
            
            # Generate shot context
            shot_context = self._generate_shot_context(shot_type)
            
            # Generate player state
            player_state = self._generate_player_state()
            
            goal_record = {
                'goal_id': f"{player_id}_{goal_idx:05d}",
                'player_id': player_id,
                'zone': zone,
                'zone_name': ZONE_NAMES[zone],
                'shot_type': shot_type,
                **match_context,
                **shot_context,
                **player_state
            }
            
            data.append(goal_record)
        
        df = pd.DataFrame(data)
        return df
    
    def _sample_shot_type(self, player_id: str) -> str:
        """Sample shot type based on player distribution."""
        dist = PLAYER_SHOT_TYPE_DISTRIBUTION[player_id]
        return np.random.choice(
            list(dist.keys()),
            p=list(dist.values())
        )
    
    def _sample_zone(self, player_id: str, shot_type: str) -> int:
        """Sample goal zone based on player and shot type."""
        zone_probs = PLAYER_ZONE_DISTRIBUTIONS[player_id][shot_type]
        return np.random.choice(6, p=zone_probs)
    
    def _generate_match_context(
        self, 
        player_id: str,
        start_year: int,
        end_year: int
    ) -> Dict:
        """Generate match context features."""
        
        # Sample competition
        comp_dist = COMPETITION_DISTRIBUTION[player_id]
        competition = np.random.choice(
            list(comp_dist.keys()),
            p=list(comp_dist.values())
        )
        
        # Generate date
        start_date = datetime(start_year, 8, 1)
        end_date = datetime(end_year, 5, 31)
        days_range = (end_date - start_date).days
        random_days = random.randint(0, days_range)
        match_date = start_date + timedelta(days=random_days)
        
        # Venue (slight home advantage)
        venue = np.random.choice(['home', 'away', 'neutral'], p=[0.50, 0.45, 0.05])
        
        # Opponent strength
        opponent_strength = np.random.choice(
            ['weak', 'medium', 'strong', 'top'],
            p=[0.20, 0.40, 0.30, 0.10]
        )
        
        # Match minute (goals more likely in certain periods)
        minute_weights = self._get_minute_weights()
        minute = np.random.choice(range(1, 121), p=minute_weights)
        
        # Period
        if minute <= 45:
            period = 'first_half'
        elif minute <= 90:
            period = 'second_half'
        else:
            period = 'extra_time'
        
        # Score differential at time of goal
        score_diff = np.random.choice(
            range(-3, 4),
            p=[0.03, 0.07, 0.15, 0.35, 0.25, 0.10, 0.05]
        )
        
        # Game state
        if score_diff > 0:
            game_state = 'winning'
        elif score_diff < 0:
            game_state = 'losing'
        else:
            game_state = 'drawing'
        
        return {
            'competition_type': competition,
            'match_date': match_date.strftime('%Y-%m-%d'),
            'season': f"{match_date.year}-{match_date.year + 1}" if match_date.month >= 8 else f"{match_date.year - 1}-{match_date.year}",
            'venue': venue,
            'opponent_strength': opponent_strength,
            'minute': minute,
            'period': period,
            'score_diff': score_diff,
            'game_state': game_state
        }
    
    def _get_minute_weights(self) -> np.ndarray:
        """Get probability weights for each minute (goals more likely at certain times)."""
        weights = np.ones(120)
        
        # Higher probability near end of halves
        weights[40:46] *= 1.3  # End of first half
        weights[85:91] *= 1.5  # End of second half (most goals)
        weights[44:46] *= 1.2  # Stoppage time first half
        weights[89:94] *= 1.4  # Stoppage time second half
        
        # Slightly lower at very start
        weights[0:10] *= 0.8
        
        # Extra time less common
        weights[90:] *= 0.3
        
        # Normalize
        weights = weights / weights.sum()
        return weights
    
    def _generate_shot_context(self, shot_type: str) -> Dict:
        """Generate shot context features."""
        
        # Body part (dependent on shot type)
        if shot_type == 'header':
            body_part = 'head'
        elif shot_type == 'penalty':
            body_part = np.random.choice(['right_foot', 'left_foot'], p=[0.85, 0.15])
        else:
            body_part = np.random.choice(
                ['right_foot', 'left_foot', 'head'],
                p=[0.65, 0.25, 0.10]
            )
        
        # Assist type
        if shot_type == 'penalty':
            assist_type = 'none'
        elif shot_type == 'free_kick':
            assist_type = 'set_piece'
        else:
            assist_type = np.random.choice(
                ['through_ball', 'cross', 'cutback', 'individual', 'set_piece', 'rebound'],
                p=[0.20, 0.25, 0.15, 0.20, 0.10, 0.10]
            )
        
        # Distance zone (1=close, 4=far)
        if shot_type == 'penalty':
            distance_zone = 2  # Penalty spot
        elif shot_type == 'header':
            distance_zone = np.random.choice([1, 2, 3], p=[0.50, 0.40, 0.10])
        else:
            distance_zone = np.random.choice([1, 2, 3, 4], p=[0.30, 0.40, 0.20, 0.10])
        
        # Angle score (0=wide, 1=central)
        if shot_type == 'penalty':
            angle_score = 0.9  # Central
        else:
            angle_score = np.random.beta(3, 2)  # Slightly favoring central
        
        return {
            'body_part': body_part,
            'assist_type': assist_type,
            'distance_zone': distance_zone,
            'angle_score': round(angle_score, 2)
        }
    
    def _generate_player_state(self) -> Dict:
        """Generate player state features."""
        
        # Goals already scored in this match
        goals_in_match = np.random.choice(
            [0, 1, 2, 3],
            p=[0.60, 0.30, 0.08, 0.02]
        )
        
        # Recent form (goals in last 5 matches)
        recent_form = np.random.poisson(2.5)  # Average ~2.5 goals per 5 matches
        recent_form = min(recent_form, 10)
        
        # Season goals
        season_goals = np.random.randint(0, 40)
        
        # Fatigue score (0-1, higher = more tired)
        fatigue_score = np.random.beta(2, 5)  # Usually low fatigue for goals
        
        return {
            'goals_in_match': goals_in_match,
            'recent_form': recent_form,
            'season_goals': season_goals,
            'fatigue_score': round(fatigue_score, 2)
        }


def generate_dataset(
    output_dir: str = "data/raw",
    ronaldo_goals: int = 900,
    mbappe_goals: int = 400,
    seed: int = 42,
    combined_filename: str = "all_goals.csv"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate complete synthetic dataset for both players."""
    
    config = load_config("config/config.yaml")
    generator = SyntheticDataGenerator(config, seed=seed)
    
    # Generate data for Ronaldo
    print(f"Generating {ronaldo_goals} synthetic goals for Cristiano Ronaldo...")
    ronaldo_df = generator.generate_player_data(
        "ronaldo", 
        ronaldo_goals,
        start_year=2009,  # Real Madrid onwards
        end_year=2024
    )
    
    # Generate data for Mbappe
    print(f"Generating {mbappe_goals} synthetic goals for Kylian Mbappe...")
    mbappe_df = generator.generate_player_data(
        "mbappe",
        mbappe_goals,
        start_year=2016,  # Professional career
        end_year=2024
    )
    
    # Save individual player data
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    ronaldo_path = Path(output_dir) / "ronaldo_goals.csv"
    mbappe_path = Path(output_dir) / "mbappe_goals.csv"
    
    ronaldo_df.to_csv(ronaldo_path, index=False)
    mbappe_df.to_csv(mbappe_path, index=False)
    
    print(f"Saved Ronaldo data to {ronaldo_path}")
    print(f"Saved Mbappe data to {mbappe_path}")
    
    # Combine and save
    combined_df = pd.concat([ronaldo_df, mbappe_df], ignore_index=True)
    combined_path = Path(output_dir) / combined_filename
    combined_df.to_csv(combined_path, index=False)
    print(f"Saved combined data to {combined_path}")
    
    # Print summary statistics
    print("\n=== Dataset Summary ===")
    print(f"Total goals: {len(combined_df)}")
    print(f"\nZone distribution:")
    print(combined_df['zone_name'].value_counts())
    print(f"\nShot type distribution:")
    print(combined_df['shot_type'].value_counts())
    
    return ronaldo_df, mbappe_df


def create_sample_data(output_path: str = "data/sample_data.csv", num_samples: int = 100):
    """Create a small sample dataset for testing."""
    config = load_config("config/config.yaml")
    generator = SyntheticDataGenerator(config, seed=42)
    
    # Generate sample data
    ronaldo_sample = generator.generate_player_data("ronaldo", num_samples // 2)
    mbappe_sample = generator.generate_player_data("mbappe", num_samples // 2)
    
    sample_df = pd.concat([ronaldo_sample, mbappe_sample], ignore_index=True)
    sample_df = sample_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(output_path, index=False)
    
    print(f"Created sample dataset with {len(sample_df)} records at {output_path}")
    return sample_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic goal data")
    parser.add_argument("--player", type=str, help="Player name to generate data for")
    parser.add_argument("--num_goals", type=int, default=500, help="Number of goals to generate")
    parser.add_argument("--output", type=str, default="data/raw", help="Output directory")
    parser.add_argument("--sample", action="store_true", help="Generate sample data only")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    if args.sample:
        create_sample_data()
    else:
        generate_dataset(
            output_dir=args.output,
            seed=args.seed
        )
