import torch
import torch.nn as nn


class FailureClassifier(nn.Module):

    def __init__(
        self,
        input_features: int,
        hidden_dims=(64, 32),
        dropout=0.2,
    ):
        super().__init__()

        hidden_1, hidden_2 = hidden_dims

        self.network = nn.Sequential(
            nn.Linear(input_features, hidden_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Linear(hidden_2, 1),
        )

    def forward(self, x):
        return self.network(x)
