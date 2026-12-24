"""
my_train.py
author: Ever Miller
Holds all decoder models for neural sequences to phoneme probabilities.

Every model takes neural features [batch, time, 512] and the recording day of each trial,
and returns phoneme logits [batch, windows, 41] for CTC decoding. They share the same day layer
and CNN, so the only difference between them is how they model time:

    CnnDecoder             no memory, each window is decoded on its own
    CnnGruDecoder          a GRU, which sees everything up to the current window
    CnnTransformerDecoder  self-attention, which sees the whole sentence

Train them with train.py
"""

import math

import torch
import torch.nn as nn

from rnn_model import GRUDecoder

# =========================================================================================================
# Shared building blocks
# =========================================================================================================

class DayInputLayer(nn.Module):
    """
    Neural signals drift between recording days. This gives each day its own linear layer,
    started at the identity, that maps the day's features into a common space.

    With shared=True every day uses the same layer. That is the control for the day-layer ablation:
    the linear layer, Softsign and dropout all stay, and only the day-specific part is removed.
    """
    def __init__(self, neural_dim, n_days, dropout, shared=False):
        super().__init__()
        self.shared = shared
        n_layers = 1 if shared else n_days
        # the trainer finds these by the "day_" in their names to give them their own learning rate
        self.day_weights = nn.ParameterList([nn.Parameter(torch.eye(neural_dim)) for _ in range(n_layers)])
        self.day_biases = nn.ParameterList([nn.Parameter(torch.zeros(1, neural_dim)) for _ in range(n_layers)])
        self.activation = nn.Softsign()  # basically a shallower tanh
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, day_idx):
        layers = [0 if self.shared else int(d) for d in day_idx]
        weights = torch.stack([self.day_weights[i] for i in layers], dim=0)
        biases = torch.cat([self.day_biases[i] for i in layers], dim=0).unsqueeze(1)

        # [B, T, 512] x [B, 512, 512] -> [B, T, 512]
        x = torch.einsum("btd,bdk->btk", x, weights) + biases
        return self.dropout(self.activation(x))


class ResCnnBlock(nn.Module):
    """
    Residual CNN block
    Processes the input through two convolutional layers and adds the original
    input back to the result. Helping to prevent vanishing gradients in deep networks
    """
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1),
            nn.LeakyReLU(0.1),
            nn.Dropout(dropout),

            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1)
        )
        self.last_relu = nn.LeakyReLU(0.1)

    def forward(self, x):
        return self.last_relu(x + self.block(x))


class PatchCnn(nn.Module):
    """
    Cuts the recording into overlapping windows and turns each one into a feature vector.

    1. Reshape the 512 features into 8 maps (4 arrays x 2 signal types) of 8x8 electrodes.
       NOTE: this assumes the 64 channels of each array are stored in grid order. The dataset
       notes don't say whether they are.
    2. Stack patch_size time steps as channels, moving patch_stride steps at a time.
    3. Run each window through a small residual CNN.
    """
    def __init__(self, patch_size, patch_stride, hidden_dim, n_layers, dropout):
        super().__init__()
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.out_dim = hidden_dim * 64

        self.tower = nn.Sequential(
            nn.Conv2d(8 * patch_size, hidden_dim, 3, 1, 1),
            nn.LeakyReLU(0.1),
            *[ResCnnBlock(hidden_dim, dropout) for _ in range(n_layers)],
            nn.Flatten()
        )

    def forward(self, x):
        B, T, _ = x.shape

        # [B, T, 8, 8, 8]
        x = x.reshape(B, T, 8, 8, 8)

        # [B, windows, 8, 8, 8, patch_size]
        x = x.unfold(dimension=1, size=self.patch_size, step=self.patch_stride)
        windows = x.shape[1]

        # [B * windows, 8 * patch_size, 8, 8]
        x = x.permute(0, 1, 2, 5, 3, 4).reshape(B * windows, 8 * self.patch_size, 8, 8)

        # [B, windows, hidden_dim * 64]
        return self.tower(x).view(B, windows, self.out_dim)


class PositionalEncoder(nn.Module):
    """
    Injects information about the position of the tokens in the sequence. The positional encodings have
    the same dimension as the embeddings, so the two can be summed.
    """
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Create a matrix of shape [max_len, 1] representing position indices (0, 1, 2...)
        position = torch.arange(max_len).unsqueeze(1)

        # Calculate frequencies for the sine and cosine functions
        # This uses a geometric progression of wavelengths from 2pi to 10000*2pi
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))

        # Apply sine to even indices and cosine to odd indices
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)

        # Save with model
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [B, windows, d_model]
        return self.dropout(x + self.pe[:, :x.size(1)])


# =========================================================================================================
# Decoder architectures
# =========================================================================================================

class CnnDecoder(nn.Module):
    """
    A pure CNN decoder. Each prediction only sees its own window
    (14 time steps of 20 ms = 280 ms), so it has no memory of the rest of the sentence.
    """
    def __init__(self, neural_dim, n_days, n_classes, patch_size, patch_stride,
                 conv_hidden_dim=64, cnn_layers=2, cnn_dropout=0.0,
                 input_dropout=0.2, shared_day_layer=False):
        super().__init__()
        self.day_layer = DayInputLayer(neural_dim, n_days, input_dropout, shared_day_layer)
        self.cnn = PatchCnn(patch_size, patch_stride, conv_hidden_dim, cnn_layers, cnn_dropout)
        self.out = nn.Linear(self.cnn.out_dim, n_classes)
        nn.init.xavier_uniform_(self.out.weight)

    def forward(self, x, day_idx):
        return self.out(self.cnn(self.day_layer(x, day_idx)))


class CnnGruDecoder(nn.Module):
    """
    CNN + GRU. The CNN extracts features from each window and the GRU models how they
    change over time.
    """
    def __init__(self, neural_dim, n_days, n_classes, patch_size, patch_stride,
                 n_units=512, n_layers=4, rnn_dropout=0.4,
                 conv_hidden_dim=64, cnn_layers=2, cnn_dropout=0.0,
                 input_dropout=0.2, shared_day_layer=False):
        super().__init__()
        self.day_layer = DayInputLayer(neural_dim, n_days, input_dropout, shared_day_layer)
        self.cnn = PatchCnn(patch_size, patch_stride, conv_hidden_dim, cnn_layers, cnn_dropout)
        self.proj = nn.Linear(self.cnn.out_dim, n_units)

        self.gru = nn.GRU(
            input_size=n_units,
            hidden_size=n_units,
            num_layers=n_layers,
            dropout=rnn_dropout,  # only applied between the GRU layers
            batch_first=True,
        )

        # Orthogonal is usually good for RNNs, following the baseline implementation
        for name, param in self.gru.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)

        # Learned initial hidden state for the gru
        self.h0 = nn.Parameter(nn.init.xavier_uniform_(torch.zeros(1, 1, n_units)))

        self.out = nn.Linear(n_units, n_classes)
        nn.init.xavier_uniform_(self.out.weight)

    def forward(self, x, day_idx):
        feats = self.proj(self.cnn(self.day_layer(x, day_idx)))
        h0 = self.h0.expand(self.gru.num_layers, feats.shape[0], -1).contiguous()
        output, _ = self.gru(feats, h0)
        return self.out(output)


class CnnTransformerDecoder(nn.Module):
    """
    CNN + Transformer. The CNN extracts features from each window and self-attention relates
    every window to every other one, including later ones.

    Dropout is applied to the attention weights, the feed-forward layers and every layer's output,
    so it has to be much lower than the GRU's 0.4. Layers are normalized before each step
    (norm_first), which trains more stably.
    """
    def __init__(self, neural_dim, n_days, n_classes, patch_size, patch_stride,
                 n_units=512, n_layers=4, n_heads=8, dim_feedforward=1024, transformer_dropout=0.1,
                 conv_hidden_dim=64, cnn_layers=2, cnn_dropout=0.0,
                 input_dropout=0.2, shared_day_layer=False):
        super().__init__()
        self.day_layer = DayInputLayer(neural_dim, n_days, input_dropout, shared_day_layer)
        self.cnn = PatchCnn(patch_size, patch_stride, conv_hidden_dim, cnn_layers, cnn_dropout)
        self.proj = nn.Linear(self.cnn.out_dim, n_units)

        self.pos_encoder = PositionalEncoder(n_units, dropout=transformer_dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=n_units,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=transformer_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers,
                                                         norm=nn.LayerNorm(n_units), enable_nested_tensor=False)

        self.out = nn.Linear(n_units, n_classes)
        nn.init.xavier_uniform_(self.out.weight)

    def forward(self, x, day_idx, padding_mask=None):
        # padding_mask: [B, windows], True where the window is only padding
        feats = self.proj(self.cnn(self.day_layer(x, day_idx)))
        encoded = self.transformer_encoder(self.pos_encoder(feats), src_key_padding_mask=padding_mask)
        return self.out(encoded)


# =========================================================================================================
# Building a model from a config
# =========================================================================================================

def build_model(args):
    """ Builds the model named by args.model.type, see configs/ """
    m = args['model']
    common = dict(
        neural_dim=m['n_input_features'],
        n_days=len(args['dataset']['sessions']),
        n_classes=args['dataset']['n_classes'],
        patch_size=m['patch_size'],
        patch_stride=m['patch_stride'],
        input_dropout=m['input_network']['input_layer_dropout'],
    )

    # the UC Davis baseline
    if m['type'] == 'gru':
        return GRUDecoder(n_units=m['n_units'], n_layers=m['n_layers'], rnn_dropout=m['rnn_dropout'], **common)

    common.update(
        conv_hidden_dim=m['conv_hidden_dim'],
        cnn_layers=m['cnn_layers'],
        cnn_dropout=m['cnn_dropout'],
        shared_day_layer=m['shared_day_layer'],
    )
    if m['type'] == 'cnn':
        return CnnDecoder(**common)
    if m['type'] == 'cnn_gru':
        return CnnGruDecoder(n_units=m['n_units'], n_layers=m['n_layers'], rnn_dropout=m['rnn_dropout'], **common)
    if m['type'] == 'cnn_transformer':
        return CnnTransformerDecoder(n_units=m['n_units'], n_layers=m['n_layers'], n_heads=m['n_heads'],
                                     dim_feedforward=m['dim_feedforward'],
                                     transformer_dropout=m['transformer_dropout'], **common)
    raise ValueError(f"Unknown model type: {m['type']}")
