from torch import nn
import torch


# TEMPORAL ATTENTION
class TemporalAttention(nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Linear(hidden_dim, 1)

    def forward(self, x):

        scores = self.attention(x)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(weights * x, dim=1)

        return context


# SMTA-NET
class SMTANet(nn.Module):

    def __init__(self, num_features, num_stocks, hidden_dim=64, stock_embedding_dim=8):

        super().__init__()

        # STOCK EMBEDDING
        self.stock_embedding = nn.Embedding(
            num_embeddings=num_stocks, embedding_dim=stock_embedding_dim
        )

        # SHORT BRANCH
        self.short_lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )

        self.short_attention = TemporalAttention(hidden_dim * 2)

        # LONG BRANCH
        self.long_lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )

        self.long_attention = TemporalAttention(hidden_dim * 2)

        # FUSION
        fusion_dim = hidden_dim * 4 + stock_embedding_dim

        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, short_x, long_x, stock_ids):

        # SHORT BRANCH
        short_out, _ = self.short_lstm(short_x)
        short_context = self.short_attention(short_out)

        # LONG BRANCH
        long_out, _ = self.long_lstm(long_x)
        long_context = self.long_attention(long_out)

        # STOCK EMBEDDING
        stock_embed = self.stock_embedding(stock_ids)

        # CONCATENATION
        fused = torch.cat([short_context, long_context, stock_embed], dim=1)

        # OUTPUT
        output = self.fusion(fused)

        return output
