# src/model.py
"""PyTorch model definition for a fully-connected regressor."""

from typing import List, Sequence

import torch
import torch.nn as nn


class FCNRegressor(nn.Module):
    """
    Fully-connected neural network for regression.

    Parameters
    ----------
    input_dim : int
        Number of input features.
    hidden_units : Sequence[int]
        Sizes of hidden layers, in order.
    dropout : float
        Dropout probability between hidden layers.
    """

    def __init__(
        self, input_dim: int, hidden_units: Sequence[int], dropout: float = 0.0
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = input_dim
        for out_dim in hidden_units:
            layers.append(nn.Linear(in_dim, out_dim))
            # use non-inplace activation to keep clear computational graph
            layers.append(nn.ReLU(inplace=False))
            if dropout and dropout > 0.0:
                layers.append(nn.Dropout(p=dropout))
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # squeeze last dim so output is (batch,)
        return self.model(x).squeeze(-1)
