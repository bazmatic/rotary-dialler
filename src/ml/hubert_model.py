"""DistilHuBERT-based classifier for rotary dial digits."""

import torch
import torch.nn as nn
from transformers import HubertModel


class RotaryDialHuBERT(nn.Module):
    """Fine-tuned DistilHuBERT for 10-class digit classification.

    Freezes the feature extractor, fine-tunes the encoder,
    adds a classification head on top of the pooled hidden states.
    """

    def __init__(self, num_classes: int = 10, freeze_feature_extractor: bool = True):
        super().__init__()

        self.hubert = HubertModel.from_pretrained("ntu-spml/distilhubert")

        if freeze_feature_extractor:
            for param in self.hubert.feature_extractor.parameters():
                param.requires_grad = False

        hidden_size = self.hubert.config.hidden_size  # 768

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            input_values: Raw audio waveform tensor of shape (batch, samples).

        Returns:
            Logits of shape (batch, num_classes).
        """
        outputs = self.hubert(input_values)
        # Mean-pool over time dimension
        hidden = outputs.last_hidden_state.mean(dim=1)
        logits = self.classifier(hidden)
        return logits
