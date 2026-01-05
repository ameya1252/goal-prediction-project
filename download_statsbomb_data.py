"""
Download real goal data from StatsBomb's free open data.
This script extracts goals with shot end locations and converts them
to the format needed for goal zone prediction.
"""

from pathlib import Path

from statsbombpy import sb
import pandas as pd
import numpy as np

# Pitch/goal geometry (StatsBomb: 120 x 80, goal centered at y=40, posts at y=36/44, line at x=120)
PITCH_LENGTH = 120
PITCH_WIDTH = 80
GOAL_LINE_X = 120.0
LEFT_POST_Y = 36.0
RIGHT_POST_Y = 44.0
GOAL_CENTER_Y = 40.0
GOAL_HEIGHT = 2.4  # StatsBomb z max for crossbar ≈2.4

# Zone boundaries (dividing goal into 6 zones: 2 rows x 3 columns)
# X = horizontal (0 = left post, 8 = right post from shooter's view)
# Z = vertical (0 = ground, ~2.67 = crossbar)
def get_goal_zone(end_y, end_z):
    """
    Convert shot end location to zone (0-5).
    
    StatsBomb end_location for goals:
    - end_y: horizontal position (36 = left post, 44 = right post) 
    - end_z: height (0 = ground level, ~2.4 = crossbar)
    
    Zones:
    ┌───────────┬───────────┬───────────┐
    │ TOP-LEFT  │TOP-CENTER │ TOP-RIGHT │
    │    (0)    │    (1)    │    (2)    │
    ├───────────┼───────────┼───────────┤
    │BOTTOM-LEFT│BOT-CENTER │BOTTOM-RIGHT│
    │    (3)    │    (4)    │    (5)    │
    └───────────┴───────────┴───────────┘
    """
    # Normalize y to 0-1 (left to right from shooter's perspective)
    # Goal posts are at y=36 and y=44 in StatsBomb coordinates
    y_normalized = (end_y - LEFT_POST_Y) / (RIGHT_POST_Y - LEFT_POST_Y)  # 0 = left, 1 = right
    y_normalized = np.clip(y_normalized, 0, 1)
    
    # Normalize z to 0-1 (bottom to top)
    z_normalized = end_z / GOAL_HEIGHT if end_z else 0.3  # Default to lower if missing
    z_normalized = np.clip(z_normalized, 0, 1)
    
    # Determine column (0=left, 1=center, 2=right)
    if y_normalized < 0.33:
        col = 0  # left
    elif y_normalized < 0.67:
        col = 1  # center
    else:
        col = 2  # right
    
    # Determine row (0=top, 1=bottom)
    if z_normalized > 0.5:
        row = 0  # top
    else:
        row = 1  # bottom
    
    zone = row * 3 + col
    return zone


def download_competition_goals(competition_id, season_id, competition_name=""):
    """Download all goals from a specific competition/season."""
    
    print(f"Fetching matches for {competition_name}...")
    matches = sb.matches(competition_id=competition_id, season_id=season_id)
    
    all_goals = []
    
    for idx, match in matches.iterrows():
        match_id = match['match_id']
        print(f"  Processing match {idx+1}/{len(matches)}: {match['home_team']} vs {match['away_team']}")
        
        try:
            # Get events with split=True to separate shots
            events = sb.events(match_id=match_id, split=True, flatten_attrs=True)
            shots = events.get('shots', pd.DataFrame())
            
            if shots.empty:
                continue
            
            # Filter for goals only
            goals = shots[shots['shot_outcome'] == 'Goal'].copy()
            
            for _, goal in goals.iterrows():
                # Extract end location (where ball entered goal)
                end_loc = goal.get('shot_end_location', [None, None, None])
                if isinstance(end_loc, (list, tuple)) and len(end_loc) >= 2:
                    # StatsBomb order: [x, y, z]; y is horizontal across the goal mouth
                    end_x = end_loc[0]
                    end_y = end_loc[1]
                    end_z = end_loc[2] if len(end_loc) > 2 else 0.5  # height
                else:
                    continue  # Skip if no end location
                
                # Calculate zone
                zone = get_goal_zone(end_y, end_z)
                
                shot_loc = goal.get('location', [None, None])
                distance, angle_rad = shot_distance_and_angle(shot_loc)
                angle_score = 0.0 if angle_rad is None else float(angle_rad / np.pi)  # 0..1 roughly
                distance_zone = bucket_distance(distance)

                goal_record = {
                    'goal_id': goal.get('id', ''),
                    'player_id': str(goal.get('player_id', '')),
                    'player_name': goal.get('player', ''),
                    'team': goal.get('team', ''),
                    'competition_type': competition_name,
                    'match_date': match['match_date'],
                    'venue': 'home' if goal.get('team') == match['home_team'] else 'away',
                    'minute': goal.get('minute', 0),
                    'period': 'first_half' if goal.get('period', 1) == 1 else 'second_half',
                    'shot_type': goal.get('shot_type', 'Open Play').lower().replace(' ', '_'),
                    'body_part': goal.get('shot_body_part', 'Right Foot').lower().replace(' ', '_'),
                    'shot_technique': goal.get('shot_technique', ''),
                    'end_y': end_y,
                    'end_z': end_z,
                    'shot_start_x': shot_loc[0] if isinstance(shot_loc, (list, tuple)) and len(shot_loc) > 0 else None,
                    'shot_start_y': shot_loc[1] if isinstance(shot_loc, (list, tuple)) and len(shot_loc) > 1 else None,
                    'zone': zone,
                    'zone_name': ['top_left', 'top_center', 'top_right', 
                                  'bottom_left', 'bottom_center', 'bottom_right'][zone],
                    'xg': goal.get('shot_statsbomb_xg', 0),
                    'distance_zone': distance_zone,
                    'angle_score': angle_score,
                    'opponent_strength': goal.get('opponent_strength', 'unknown'),
                    'game_state': goal.get('game_state', 'unknown'),
                    'assist_type': goal.get('shot_type', 'open_play').lower(),
                    'goals_in_match': goal.get('player_num', 0),
                    'recent_form': goal.get('player_recent_form', 0),
                    'season_goals': goal.get('player_season_shots_total', 0),
                    'fatigue_score': goal.get('player_fatigue', 0),
                    'score_diff': goal.get('score_diff', 0)
                }
                all_goals.append(goal_record)
                
        except Exception as e:
            print(f"    Error processing match {match_id}: {e}")
            continue
    
    return pd.DataFrame(all_goals)


def main():
    """Download goals from multiple free competitions."""
    
    print("=" * 60)
    print("STATSBOMB GOAL DATA DOWNLOADER")
    print("=" * 60)
    
    # List available free competitions
    print("\nAvailable free competitions:")
    comps = sb.competitions()
    print(comps[['competition_id', 'season_id', 'competition_name', 'season_name']].head(20))
    
    # Key free competitions with good data:
    competitions = [
        # FIFA World Cup 2022
        (43, 106, "world_cup"),
        # Euro 2024
        (55, 282, "international"),
        # La Liga 2020/2021
        (11, 90, "league"),
        # Premier League 2003/2004 (Invincibles season)
        (2, 44, "league"),
        # Champions League 2018/2019
        (16, 4, "champions_league"),
        # Women's World Cup 2023
        (72, 107, "international"),
    ]
    
    all_data = []
    
    for comp_id, season_id, comp_type in competitions:
        try:
            df = download_competition_goals(comp_id, season_id, comp_type)
            all_data.append(df)
            print(f"  ✓ Got {len(df)} goals")
        except Exception as e:
            print(f"  ✗ Error: {e}")
    
    # Combine all data
    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        
        # Save to CSV
        output_path = Path("data/raw/all_goals.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(output_path, index=False)
        
        print("\n" + "=" * 60)
        print(f"✅ DOWNLOAD COMPLETE!")
        print(f"   Total goals: {len(combined)}")
        print(f"   Saved to: {output_path}")
        print("=" * 60)
        
        # Show zone distribution
        print("\nZone distribution:")
        print(combined['zone_name'].value_counts())
        
        return combined
    
    return None


if __name__ == "__main__":
    main()
def shot_distance_and_angle(shot_loc):
    """Compute distance to goal center and open-play angle to the posts."""
    if not isinstance(shot_loc, (list, tuple)) or len(shot_loc) < 2:
        return None, None
    x, y = float(shot_loc[0]), float(shot_loc[1])
    # Distance in pitch units to goal center
    dx = GOAL_LINE_X - x
    dy = GOAL_CENTER_Y - y
    distance = np.hypot(dx, dy)
    
    # Angle between vectors to posts
    left_vec = np.array([GOAL_LINE_X - x, LEFT_POST_Y - y])
    right_vec = np.array([GOAL_LINE_X - x, RIGHT_POST_Y - y])
    left_norm = np.linalg.norm(left_vec)
    right_norm = np.linalg.norm(right_vec)
    if left_norm == 0 or right_norm == 0:
        angle = None
    else:
        cos_angle = np.clip(np.dot(left_vec, right_vec) / (left_norm * right_norm), -1.0, 1.0)
        angle = float(np.arccos(cos_angle))  # radians
    return float(distance), angle


def bucket_distance(distance):
    """Map continuous distance to a 1-4 distance zone."""
    if distance is None:
        return 2
    # Rough buckets: 0-12yd, 12-18, 18-25, 25+
    if distance < 12:
        return 1
    if distance < 18:
        return 2
    if distance < 25:
        return 3
    return 4
