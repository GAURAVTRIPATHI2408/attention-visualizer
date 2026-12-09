
import torch
import torch.nn as nn

from src.attention import BahdanauAttention


class Encoder(nn.Module):

    def __init__(
        self,
        input_dim,
        embedding_dim,
        hidden_dim,
        num_layers=1,
        dropout=0.2,
        padding_idx=0
    ):

        super(Encoder, self).__init__()

        self.embedding = nn.Embedding(
            input_dim,
            embedding_dim,
            padding_idx=padding_idx
        )

        self.dropout = nn.Dropout(dropout)

        self.gru = nn.GRU(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

    def forward(self, source):

        # Convert word IDs into embeddings
        embedded = self.dropout(self.embedding(source))

        # Process complete source sentence
        outputs, hidden = self.gru(embedded)

        return outputs, hidden


class Decoder(nn.Module):

    def __init__(
        self,
        output_dim,
        embedding_dim,
        hidden_dim,
        num_layers=1,
        dropout=0.2,
        padding_idx=0
    ):

        super(Decoder, self).__init__()

        self.embedding = nn.Embedding(
            output_dim,
            embedding_dim,
            padding_idx=padding_idx
        )

        self.attention = BahdanauAttention(
            hidden_dim,
            hidden_dim
        )

        self.gru = nn.GRU(
            embedding_dim + hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.fc_out = nn.Linear(
            hidden_dim * 2 + embedding_dim,
            output_dim
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden, encoder_outputs, mask=None):

        # input_token shape: [batch_size]
        input_token = input_token.unsqueeze(1)

        embedded = self.dropout(
            self.embedding(input_token)
        )

        # Get current decoder hidden state
        decoder_hidden = hidden[-1]

        # Calculate attention and context
        context, attention_weights = self.attention(
            decoder_hidden,
            encoder_outputs,
            mask
        )

        context = context.unsqueeze(1)

        # Combine embedding and context
        gru_input = torch.cat(
            (embedded, context),
            dim=2
        )

        output, hidden = self.gru(
            gru_input,
            hidden
        )

        output = output.squeeze(1)
        embedded = embedded.squeeze(1)

        context = context.squeeze(1)

        # Predict next target word
        prediction = self.fc_out(
            torch.cat(
                (output, context, embedded),
                dim=1
            )
        )

        return prediction, hidden, attention_weights


class Seq2Seq(nn.Module):

    def __init__(
        self,
        encoder,
        decoder,
        source_pad_idx,
        device
    ):

        super(Seq2Seq, self).__init__()

        self.encoder = encoder
        self.decoder = decoder

        self.source_pad_idx = source_pad_idx
        self.device = device

    def forward(
        self,
        source,
        target,
        teacher_forcing_ratio=0.5
    ):

        batch_size = source.shape[0]
        target_length = target.shape[1]
        target_vocab_size = self.decoder.embedding.num_embeddings

        # Encoder processes source sentence
        encoder_outputs, hidden = self.encoder(source)

        # Create padding mask
        mask = source != self.source_pad_idx

        # Store predictions
        outputs = torch.zeros(
            batch_size,
            target_length,
            target_vocab_size,
            device=self.device
        )

        attention_weights = torch.zeros(
            batch_size,
            target_length,
            source.shape[1],
            device=self.device
        )

        # First decoder input is SOS token
        input_token = target[:, 0]

        for t in range(1, target_length):

            prediction, hidden, attention = self.decoder(
                input_token,
                hidden,
                encoder_outputs,
                mask
            )

            outputs[:, t, :] = prediction
            attention_weights[:, t, :] = attention

            # Teacher forcing
            if torch.rand(1).item() < teacher_forcing_ratio:
                input_token = target[:, t]
            else:
                input_token = prediction.argmax(dim=1)

        return outputs, attention_weights
