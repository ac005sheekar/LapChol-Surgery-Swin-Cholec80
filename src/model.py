import torch
import torch.nn as nn
import torchvision.models as models
from src.config import NUM_PHASES

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(1))

    def forward(self, x):
        T = x.size(0)
        return x + self.pe[:T, :]

class SwinTemporalTransformer(nn.Module):
    def __init__(self, swin_variant='swin_t', num_layers=2, nhead=8, dim_feedforward=2048, dropout=0.1, pretrained=True):
        super().__init__()
        if swin_variant == 'swin_t':
            self.backbone = models.swin_t(weights='DEFAULT' if pretrained else None)
            feat_dim = 768
        elif swin_variant == 'swin_s':
            self.backbone = models.swin_s(weights='DEFAULT' if pretrained else None)
            feat_dim = 768
        else:
            raise ValueError(f"Unsupported Swin variant: {swin_variant}")

        self.backbone.head = nn.Identity()
        self.pos_encoder = PositionalEncoding(feat_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feat_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='relu',
            batch_first=False
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(feat_dim, NUM_PHASES)

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
        feats = self.backbone(x)
        feats = feats.view(B, T, -1)
        feats = feats.permute(1, 0, 2)
        feats = self.pos_encoder(feats)
        out = self.transformer(feats)
        out = out.permute(1, 0, 2)
        logits = self.classifier(out)
        return logits