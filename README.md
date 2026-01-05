# Football Goal Placement Prediction using Deep Learning

A deep learning project that predicts which part of the goal a player is most likely to score in, based on historical data. Currently focused on **Cristiano Ronaldo** and **Kylian Mbappé**.

## Project Overview

This project uses neural networks to analyze historical goal-scoring patterns and predict the likely placement of future goals based on various contextual features.

### Goal Zones

The goal is divided into 6 zones:
```
┌─────────────────────────────────────┐
│   TOP-LEFT   │  TOP-CENTER  │ TOP-RIGHT  │
│     (1)      │     (2)      │    (3)     │
├──────────────┼──────────────┼────────────┤
│ BOTTOM-LEFT  │BOTTOM-CENTER │BOTTOM-RIGHT│
│     (4)      │     (5)      │    (6)     │
└─────────────────────────────────────┘
```

## Project Structure

```
goal_prediction_project/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── config/
│   └── config.yaml          # Configuration parameters
├── data/
│   ├── raw/                 # Raw scraped/collected data
│   ├── processed/           # Cleaned and processed data
│   └── sample_data.csv      # Sample dataset for testing
├── src/
│   ├── __init__.py
│   ├── data_collection.py   # Web scraping and data collection
│   ├── data_preprocessing.py # Data cleaning and feature engineering
│   ├── feature_engineering.py # Advanced feature creation
│   ├── dataset.py           # PyTorch Dataset class
│   ├── model.py             # Neural network architectures
│   ├── train.py             # Training pipeline
│   ├── evaluate.py          # Model evaluation
│   ├── predict.py           # Inference pipeline
│   └── utils.py             # Utility functions
├── models/
│   └── saved/               # Saved model checkpoints
├── notebooks/
│   └── exploration.ipynb    # Data exploration notebook
├── visualizations/          # Generated plots and charts
└── outputs/                 # Prediction outputs
```

## Features Used for Prediction

### Match Context Features
- Competition type (League, Champions League, World Cup, etc.)
- Home/Away status
- Match minute
- Current score differential
- Opponent strength (league position/rating)

### Player State Features
- Goals scored in current match
- Recent form (goals in last 5 matches)
- Season goal tally
- Fatigue factor (minutes played recently)

### Shot Context Features
- Shot type (Open play, Penalty, Free kick, Header)
- Body part used (Right foot, Left foot, Head)
- Assist type (Through ball, Cross, Cutback, etc.)
- Distance from goal (estimated zone)
- Angle to goal

### Historical Patterns
- Player's historical zone preferences
- Zone success rates by shot type
- Situational patterns (clutch goals, early goals, etc.)

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd goal_prediction_project

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Provide real data first
Place a CSV of **real goal events** at `data/raw/all_goals.csv` (configurable via `config.data.raw_file`). The file should already contain the target zone labels (`zone` 0–5). Required columns:

- `goal_id`, `player_id`, `zone`, `competition_type`, `match_date`, `season`, `venue`, `opponent_strength`, `minute`, `period`, `score_diff`, `game_state`, `body_part`, `assist_type`, `distance_zone`, `angle_score`, `goals_in_match`, `recent_form`, `season_goals`, `fatigue_score`

Example header + first row:
```
goal_id,player_id,zone,competition_type,match_date,season,venue,opponent_strength,minute,period,score_diff,game_state,body_part,assist_type,distance_zone,angle_score,goals_in_match,recent_form,season_goals,fatigue_score
ronaldo_wc18_group_b_1,ronaldo,5,international,2018-06-15,2017-2018,neutral,top,4,first_half,0,drawing,right_foot,through_ball,1,0.72,0,3,44,0.41
```

If you still want the synthetic demo data, pass `--use-synthetic` explicitly; otherwise the pipeline will refuse to run on synthetic-looking data.

### 1. Data Collection
```bash
# Optional: generate synthetic demo data
python src/data_collection.py --player "Cristiano Ronaldo"
python src/data_collection.py --player "Kylian Mbappe"
```

### 2. Data Preprocessing
```bash
python src/data_preprocessing.py --input data/raw/all_goals.csv --output data/processed
# If you intentionally want to preprocess synthetic data:
# python src/data_preprocessing.py --input data/raw/all_goals.csv --output data/processed --allow-synthetic
```

### 3. Training
```bash
python src/train.py --config config/config.yaml
```

### 4. Evaluation
```bash
python src/evaluate.py --model models/saved/best_model.pth
```

### 5. Prediction
```bash
python src/predict.py --player "Cristiano Ronaldo" --context "penalty,home,champions_league"
```

## Model Architecture

The project includes multiple model architectures:

1. **GoalPlacementMLP**: Multi-layer perceptron for tabular data
2. **GoalPlacementLSTM**: LSTM for sequential goal patterns
3. **GoalPlacementTransformer**: Attention-based model for complex patterns
4. **EnsembleModel**: Combination of multiple architectures

## Data Sources

- **Preferred:** Real goal-event data that includes goal placement labels (see columns above).
- **Optional:** Synthetic data generator for demos/tests (`run_pipeline.py --use-synthetic` or `run_sklearn.py --use-synthetic`).

## Extending to Other Players

To add a new player:
1. Add player profile in `config/players.yaml`
2. Collect/generate data for the player
3. Retrain the model or fine-tune existing weights

## Results

Model performance metrics are saved in `outputs/metrics/` after training.

## License

MIT License

## Contributing

Contributions are welcome! Please read the contributing guidelines before submitting PRs.
