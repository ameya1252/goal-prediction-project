"""
Goal Placement Prediction Package
=================================

A deep learning project for predicting football goal placement zones
based on historical player data and contextual features.

Modules:
    - data_collection: Web scraping and data gathering
    - data_preprocessing: Data cleaning and preparation
    - feature_engineering: Advanced feature creation
    - dataset: PyTorch Dataset implementations
    - model: Neural network architectures
    - train: Training pipeline
    - evaluate: Model evaluation
    - predict: Inference pipeline
    - utils: Utility functions
"""

__version__ = "1.0.0"
__author__ = "Goal Prediction Team"

try:
    from .utils import load_config, set_seed
except ImportError:
    pass
