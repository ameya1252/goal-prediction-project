"""
Feature Engineering Module for Goal Placement Prediction.

This module handles advanced feature creation:
1. Historical pattern features
2. Player-specific tendencies
3. Situational features
4. Interaction features
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

from utils import ZONE_NAMES


class FeatureEngineer:
    """Create advanced features for goal prediction."""
    
    def __init__(self):
        self.player_stats = {}
        self.zone_stats = {}
        self.fitted = False
        
    def fit(self, df: pd.DataFrame) -> 'FeatureEngineer':
        """Compute statistics from training data."""
        
        # Player-level statistics
        for player_id in df['player_id'].unique():
            player_df = df[df['player_id'] == player_id]
            
            self.player_stats[player_id] = {
                'zone_distribution': player_df['zone'].value_counts(normalize=True).to_dict(),
                'shot_type_distribution': player_df['shot_type'].value_counts(normalize=True).to_dict(),
                'avg_minute': player_df['minute'].mean(),
                'total_goals': len(player_df),
                'zone_by_shot_type': self._compute_zone_by_shot_type(player_df),
                'zone_by_game_state': self._compute_zone_by_game_state(player_df),
                'zone_by_body_part': self._compute_zone_by_body_part(player_df)
            }
        
        # Global zone statistics
        self.zone_stats = {
            'overall_distribution': df['zone'].value_counts(normalize=True).to_dict(),
            'zone_by_competition': self._compute_zone_by_competition(df),
            'zone_by_venue': self._compute_zone_by_venue(df)
        }
        
        self.fitted = True
        return self
    
    def _compute_zone_by_shot_type(self, df: pd.DataFrame) -> Dict:
        """Compute zone distribution by shot type."""
        result = {}
        for shot_type in df['shot_type'].unique():
            shot_df = df[df['shot_type'] == shot_type]
            result[shot_type] = shot_df['zone'].value_counts(normalize=True).to_dict()
        return result
    
    def _compute_zone_by_game_state(self, df: pd.DataFrame) -> Dict:
        """Compute zone distribution by game state."""
        result = {}
        for state in df['game_state'].unique():
            state_df = df[df['game_state'] == state]
            result[state] = state_df['zone'].value_counts(normalize=True).to_dict()
        return result
    
    def _compute_zone_by_body_part(self, df: pd.DataFrame) -> Dict:
        """Compute zone distribution by body part."""
        result = {}
        for part in df['body_part'].unique():
            part_df = df[df['body_part'] == part]
            result[part] = part_df['zone'].value_counts(normalize=True).to_dict()
        return result
    
    def _compute_zone_by_competition(self, df: pd.DataFrame) -> Dict:
        """Compute zone distribution by competition type."""
        result = {}
        for comp in df['competition_type'].unique():
            comp_df = df[df['competition_type'] == comp]
            result[comp] = comp_df['zone'].value_counts(normalize=True).to_dict()
        return result
    
    def _compute_zone_by_venue(self, df: pd.DataFrame) -> Dict:
        """Compute zone distribution by venue."""
        result = {}
        for venue in df['venue'].unique():
            venue_df = df[df['venue'] == venue]
            result[venue] = venue_df['zone'].value_counts(normalize=True).to_dict()
        return result
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add engineered features to dataframe."""
        
        if not self.fitted:
            raise ValueError("FeatureEngineer must be fitted before transform")
        
        df = df.copy()
        
        # Add player historical zone preferences
        df = self._add_player_zone_priors(df)
        
        # Add contextual zone priors
        df = self._add_contextual_priors(df)
        
        # Add interaction features
        df = self._add_interaction_features(df)
        
        # Add timing features
        df = self._add_timing_features(df)
        
        # Add pressure/clutch indicators
        df = self._add_pressure_features(df)
        
        return df
    
    def _add_player_zone_priors(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add player's historical zone preferences as features."""
        
        for zone_id in range(6):
            col_name = f'player_zone_{zone_id}_prior'
            df[col_name] = df.apply(
                lambda row: self.player_stats.get(row['player_id'], {}).get(
                    'zone_distribution', {}
                ).get(zone_id, 1/6),
                axis=1
            )
        
        return df
    
    def _add_contextual_priors(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add context-specific zone priors."""
        
        # Shot type based prior for most likely zone
        def get_shot_type_prior(row):
            player_id = row['player_id']
            shot_type = row['shot_type']
            
            if player_id in self.player_stats:
                zone_dist = self.player_stats[player_id].get('zone_by_shot_type', {}).get(shot_type, {})
                if zone_dist:
                    most_likely_zone = max(zone_dist, key=zone_dist.get)
                    return zone_dist[most_likely_zone]
            return 1/6
        
        df['shot_type_zone_prior'] = df.apply(get_shot_type_prior, axis=1)
        
        # Body part based prior
        def get_body_part_prior(row):
            player_id = row['player_id']
            body_part = row['body_part']
            
            if player_id in self.player_stats:
                zone_dist = self.player_stats[player_id].get('zone_by_body_part', {}).get(body_part, {})
                if zone_dist:
                    # Return entropy-like measure (lower = more predictable)
                    probs = list(zone_dist.values())
                    return -sum(p * np.log(p + 1e-10) for p in probs)
            return np.log(6)  # Maximum entropy
        
        df['body_part_predictability'] = df.apply(get_body_part_prior, axis=1)
        
        return df
    
    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add feature interactions."""
        
        # Distance-angle interaction
        df['distance_angle_interaction'] = df['distance_zone'] * df['angle_score']
        
        # Pressure-fatigue interaction
        df['pressure_fatigue'] = df['fatigue_score'] * (1 - df['score_diff'].clip(-1, 1).abs() / 5)
        
        # Form-season interaction (normalized)
        df['form_season_ratio'] = df['recent_form'] / (df['season_goals'] + 1)
        
        # Hat-trick potential (more pressure when on 2 goals)
        df['hat_trick_pressure'] = (df['goals_in_match'] == 2).astype(int)
        
        return df
    
    def _add_timing_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add timing-based features."""
        
        # Minute buckets
        df['minute_bucket'] = pd.cut(
            df['minute'],
            bins=[0, 15, 30, 45, 60, 75, 90, 120],
            labels=['0-15', '15-30', '30-45', '45-60', '60-75', '75-90', '90+']
        )
        
        # Late game indicator
        df['is_late_game'] = (df['minute'] >= 75).astype(int)
        
        # Stoppage time indicator
        df['is_stoppage'] = (
            ((df['minute'] > 45) & (df['minute'] <= 48)) |
            ((df['minute'] > 90) & (df['minute'] <= 95))
        ).astype(int)
        
        # First goal time (proxy for match intensity)
        df['early_goal'] = (df['minute'] <= 20).astype(int)
        
        return df
    
    def _add_pressure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add pressure/clutch situation indicators."""
        
        # Clutch situation: close game in late stages
        df['clutch_situation'] = (
            (df['minute'] >= 70) &
            (df['score_diff'].abs() <= 1)
        ).astype(int)
        
        # Comeback goal potential
        df['comeback_goal'] = (
            (df['game_state'] == 'losing') &
            (df['minute'] >= 60)
        ).astype(int)
        
        # Sealing goal (extending lead late)
        df['sealing_goal'] = (
            (df['game_state'] == 'winning') &
            (df['minute'] >= 75) &
            (df['score_diff'] <= 2)
        ).astype(int)
        
        # High stakes competition
        df['high_stakes'] = df['competition_type'].isin(
            ['champions_league', 'international', 'cup']
        ).astype(int)
        
        return df
    
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        self.fit(df)
        return self.transform(df)
    
    def get_feature_importance_hints(self) -> Dict[str, float]:
        """Get hints about potentially important features based on statistics."""
        
        hints = {}
        
        # Check if any player has strong zone preferences
        for player_id, stats in self.player_stats.items():
            zone_dist = stats.get('zone_distribution', {})
            if zone_dist:
                max_prob = max(zone_dist.values())
                if max_prob > 0.25:  # Strong preference if >25% to one zone
                    hints[f'{player_id}_has_strong_preference'] = max_prob
        
        return hints


def create_sequence_features(
    df: pd.DataFrame,
    sequence_length: int = 10,
    player_id_col: str = 'player_id'
) -> Tuple[np.ndarray, np.ndarray]:
    """Create sequential features for LSTM/Transformer models.
    
    For each goal, creates a sequence of the player's previous N goals.
    """
    
    # Sort by player and date
    df = df.sort_values(['player_id', 'match_date']).reset_index(drop=True)
    
    feature_cols = [
        'zone', 'shot_type', 'body_part', 'competition_type',
        'minute', 'score_diff', 'game_state'
    ]
    
    sequences = []
    targets = []
    
    for player_id in df[player_id_col].unique():
        player_df = df[df[player_id_col] == player_id].reset_index(drop=True)
        
        # Need at least sequence_length + 1 goals
        if len(player_df) < sequence_length + 1:
            continue
        
        for i in range(sequence_length, len(player_df)):
            # Get previous goals as sequence
            seq_df = player_df.iloc[i-sequence_length:i]
            
            # Simple encoding for sequence
            seq_features = []
            for _, row in seq_df.iterrows():
                goal_features = [
                    row['zone'],
                    hash(row['shot_type']) % 10,
                    hash(row['body_part']) % 10,
                    row['minute'] / 120,
                    (row['score_diff'] + 5) / 10
                ]
                seq_features.append(goal_features)
            
            sequences.append(seq_features)
            targets.append(player_df.iloc[i]['zone'])
    
    return np.array(sequences), np.array(targets)


def get_player_embedding_features(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Create player embedding initialization based on statistics."""
    
    embeddings = {}
    
    for player_id in df['player_id'].unique():
        player_df = df[df['player_id'] == player_id]
        
        # Create feature vector for player
        zone_dist = player_df['zone'].value_counts(normalize=True)
        zone_features = [zone_dist.get(i, 0) for i in range(6)]
        
        shot_type_dist = player_df['shot_type'].value_counts(normalize=True)
        shot_features = [
            shot_type_dist.get('open_play', 0),
            shot_type_dist.get('penalty', 0),
            shot_type_dist.get('free_kick', 0),
            shot_type_dist.get('header', 0)
        ]
        
        body_part_dist = player_df['body_part'].value_counts(normalize=True)
        body_features = [
            body_part_dist.get('right_foot', 0),
            body_part_dist.get('left_foot', 0),
            body_part_dist.get('head', 0)
        ]
        
        stats_features = [
            player_df['minute'].mean() / 120,
            player_df['score_diff'].mean() / 5,
            len(player_df) / 1000  # Normalized goal count
        ]
        
        embeddings[player_id] = np.array(
            zone_features + shot_features + body_features + stats_features
        )
    
    return embeddings


if __name__ == "__main__":
    # Test feature engineering
    import sys
    sys.path.append('.')
    
    # Load sample data
    df = pd.read_csv("data/raw/all_goals.csv")
    
    # Create feature engineer
    fe = FeatureEngineer()
    
    # Fit and transform
    df_enhanced = fe.fit_transform(df)
    
    print("Original columns:", df.columns.tolist())
    print("\nNew columns added:")
    new_cols = set(df_enhanced.columns) - set(df.columns)
    for col in sorted(new_cols):
        print(f"  - {col}")
    
    print("\nFeature importance hints:")
    hints = fe.get_feature_importance_hints()
    for hint, value in hints.items():
        print(f"  {hint}: {value:.3f}")
    
    # Test sequence features
    print("\nCreating sequence features...")
    sequences, targets = create_sequence_features(df, sequence_length=5)
    print(f"Sequence shape: {sequences.shape}")
    print(f"Targets shape: {targets.shape}")
