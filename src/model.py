"""
Neural Network Models for Goal Placement Prediction.

This module provides multiple architectures:
1. GoalPlacementMLP - Multi-layer perceptron for tabular data
2. GoalPlacementLSTM - LSTM for sequential patterns
3. GoalPlacementTransformer - Transformer for complex patterns
4. EnsembleModel - Combination of multiple models
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GoalPlacementMLP(nn.Module):
    """Multi-layer perceptron for goal placement prediction."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [256, 128, 64],
        num_classes: int = 6,
        dropout: float = 0.3,
        use_batch_norm: bool = True,
        activation: str = 'relu'
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        
        # Activation function
        activations = {
            'relu': nn.ReLU(),
            'leaky_relu': nn.LeakyReLU(0.1),
            'gelu': nn.GELU(),
            'selu': nn.SELU()
        }
        self.activation = activations.get(activation, nn.ReLU())
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(self.activation)
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, num_classes)
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_extractor(x)
        logits = self.classifier(features)
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(x)


class GoalPlacementLSTM(nn.Module):
    """LSTM model for sequential goal pattern prediction."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 6,
        dropout: float = 0.3,
        bidirectional: bool = True,
        context_dim: Optional[int] = None
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        lstm_output_dim = hidden_dim * self.num_directions
        
        self.context_dim = context_dim
        if context_dim is not None:
            self.context_fc = nn.Linear(context_dim, hidden_dim)
            classifier_input_dim = lstm_output_dim + hidden_dim
        else:
            classifier_input_dim = lstm_output_dim
        
        self.attention = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def attention_pooling(self, lstm_output: torch.Tensor) -> torch.Tensor:
        attention_weights = self.attention(lstm_output)
        attention_weights = F.softmax(attention_weights, dim=1)
        context = torch.sum(attention_weights * lstm_output, dim=1)
        return context
    
    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        lstm_output, (h_n, c_n) = self.lstm(x)
        pooled = self.attention_pooling(lstm_output)
        
        if context is not None and self.context_dim is not None:
            context_features = F.relu(self.context_fc(context))
            pooled = torch.cat([pooled, context_features], dim=1)
        
        logits = self.classifier(pooled)
        return logits


class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer."""
    
    def __init__(self, d_model: int, max_len: int = 100, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class GoalPlacementTransformer(nn.Module):
    """Transformer model for goal placement prediction."""
    
    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        dim_feedforward: int = 512,
        num_classes: int = 6,
        dropout: float = 0.1,
        max_seq_length: int = 50
    ):
        super().__init__()
        
        self.d_model = d_model
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_seq_length, dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        x = self.input_projection(x) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        encoded = self.transformer_encoder(x)
        cls_output = encoded[:, 0, :]
        logits = self.classifier(cls_output)
        return logits


class EnsembleModel(nn.Module):
    """Ensemble of multiple models."""
    
    def __init__(
        self,
        models: List[nn.Module],
        weights: Optional[List[float]] = None,
        num_classes: int = 6
    ):
        super().__init__()
        
        self.models = nn.ModuleList(models)
        self.num_models = len(models)
        
        if weights is None:
            weights = [1.0 / self.num_models] * self.num_models
        self.weights = torch.tensor(weights)
        
        self.num_classes = num_classes
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for model in self.models:
            outputs.append(F.softmax(model(x), dim=1))
        
        stacked = torch.stack(outputs, dim=0)
        weights = self.weights.to(x.device).view(-1, 1, 1)
        weighted_avg = (stacked * weights).sum(dim=0)
        
        return torch.log(weighted_avg + 1e-10)


def create_model(
    model_type: str,
    input_dim: int,
    num_classes: int = 6,
    config: Optional[Dict] = None
) -> nn.Module:
    """Factory function to create models."""
    
    config = config or {}
    
    if model_type == 'mlp':
        return GoalPlacementMLP(
            input_dim=input_dim,
            hidden_dims=config.get('hidden_layers', [256, 128, 64]),
            num_classes=num_classes,
            dropout=config.get('dropout', 0.3),
            use_batch_norm=config.get('batch_norm', True)
        )
    
    elif model_type == 'lstm':
        return GoalPlacementLSTM(
            input_dim=input_dim,
            hidden_dim=config.get('hidden_size', 128),
            num_layers=config.get('num_layers', 2),
            num_classes=num_classes,
            dropout=config.get('dropout', 0.3),
            bidirectional=config.get('bidirectional', True)
        )
    
    elif model_type == 'transformer':
        return GoalPlacementTransformer(
            input_dim=input_dim,
            d_model=config.get('d_model', 128),
            nhead=config.get('nhead', 8),
            num_encoder_layers=config.get('num_encoder_layers', 4),
            num_classes=num_classes,
            dropout=config.get('dropout', 0.1)
        )
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test models
    batch_size = 32
    input_dim = 17
    seq_len = 10
    num_classes = 6
    
    # Test MLP
    mlp = GoalPlacementMLP(input_dim, num_classes=num_classes)
    x_mlp = torch.randn(batch_size, input_dim)
    out_mlp = mlp(x_mlp)
    print(f"MLP - Input: {x_mlp.shape}, Output: {out_mlp.shape}, Params: {count_parameters(mlp):,}")
    
    # Test LSTM
    lstm = GoalPlacementLSTM(input_dim=5, num_classes=num_classes)
    x_lstm = torch.randn(batch_size, seq_len, 5)
    out_lstm = lstm(x_lstm)
    print(f"LSTM - Input: {x_lstm.shape}, Output: {out_lstm.shape}, Params: {count_parameters(lstm):,}")
    
    # Test Transformer
    transformer = GoalPlacementTransformer(input_dim=5, num_classes=num_classes)
    x_trans = torch.randn(batch_size, seq_len, 5)
    out_trans = transformer(x_trans)
    print(f"Transformer - Input: {x_trans.shape}, Output: {out_trans.shape}, Params: {count_parameters(transformer):,}")
    
    print("\nAll models working correctly!")
