import torch.nn as nn
from src.model import SwinTemporalTransformer

class SwinTemporalMultiTask(SwinTemporalTransformer):
    def __init__(self, num_tools=7, **kwargs):
        super().__init__(**kwargs)
        feat_dim = 768  # Swin-T output dimension
        self.tool_classifier = nn.Linear(feat_dim, num_tools)

    def forward(self, x):
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)
        feats = self.backbone(x)              # (B*T, feat_dim)
        feats = feats.view(B, T, -1)          # (B, T, feat_dim)
        feats = feats.permute(1, 0, 2)        # (T, B, feat_dim)
        feats = self.pos_encoder(feats)
        out = self.transformer(feats)         # (T, B, feat_dim)
        out = out.permute(1, 0, 2)            # (B, T, feat_dim)

        phase_logits = self.classifier(out)          # (B, T, NUM_PHASES)
        tool_logits = self.tool_classifier(out)      # (B, T, num_tools)
        return phase_logits, tool_logits