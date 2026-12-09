
import torch
import torch.nn as nn


class BahdanauAttention(nn.Module):

    def __init__(self, encoder_hidden_dim, decoder_hidden_dim):

        super(BahdanauAttention, self).__init__()

        self.encoder_projection = nn.Linear(
            encoder_hidden_dim,
            decoder_hidden_dim
        )

        self.decoder_projection = nn.Linear(
            decoder_hidden_dim,
            decoder_hidden_dim
        )

        self.energy = nn.Linear(
            decoder_hidden_dim,
            1
        )

    def forward(self, decoder_hidden, encoder_outputs, mask=None):

        # decoder_hidden shape:
        # [batch_size, decoder_hidden_dim]

        # encoder_outputs shape:
        # [batch_size, source_length, encoder_hidden_dim]

        decoder_hidden = decoder_hidden.unsqueeze(1)

        # Calculate attention scores
        encoder_features = self.encoder_projection(
            encoder_outputs
        )

        decoder_features = self.decoder_projection(
            decoder_hidden
        )

        combined = torch.tanh(
            encoder_features + decoder_features
        )

        scores = self.energy(combined).squeeze(-1)

        # Ignore padding tokens
        if mask is not None:
            scores = scores.masked_fill(
                mask == 0,
                -1e9
            )

        # Convert scores into attention weights
        attention_weights = torch.softmax(
            scores,
            dim=1
        )

        # Calculate context vector
        context = torch.bmm(
            attention_weights.unsqueeze(1),
            encoder_outputs
        ).squeeze(1)

        return context, attention_weights
