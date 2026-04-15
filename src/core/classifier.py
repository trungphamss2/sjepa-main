import torch
import torch.nn as nn
from src.core.vision_transformer import VisionTransformer

class NTUActionClassifier(nn.Module):
    def __init__(self, pretrained_path=None, num_frames=120, skel_input_dim=75,
                 num_classes=120, embed_dim=256, depth=8, num_heads=8):
        super().__init__()

        # 1. Base Encoder (S-JEPA ViT) — khởi tạo đúng kiến trúc bài báo
        self.encoder = VisionTransformer(
            num_frames=num_frames,
            skel_input_dim=skel_input_dim,
            embed_dim=embed_dim,   # 256 theo bài báo
            depth=depth,           # 8  theo bài báo
            num_heads=num_heads,   # 8  theo bài báo
        )

        # 2. Load Pre-trained weights if available
        if pretrained_path is not None:
            print(f"Loading Pre-trained weights from {pretrained_path}...")
            self.encoder.load_state_dict(
                torch.load(pretrained_path, map_location='cpu'), strict=False
            )

        # 3. Projection Head (Classification MLP)
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.encoder.embed_dim),
            nn.Linear(self.encoder.embed_dim, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        B = x.size(0)
        is_multi_subject = (x.dim() == 4 and x.size(1) == 2)

        # 1. Batch Merging: Đánh lừa Transformer
        if is_multi_subject:
            x = x.view(-1, x.size(2), x.size(3))   # [B*2, T, 75]

        # features: [B*2, T, embed_dim]
        features = self.encoder(x)

        # Average Pooling across Time → [B*2, embed_dim]
        global_features = torch.mean(features, dim=1)

        # 2. Subject Feature Pooling (Max Pooling dọc theo 2 bodies)
        if is_multi_subject:
            global_features = global_features.view(B, 2, -1)   # [B, 2, embed_dim]
            global_features = global_features.max(dim=1)[0]    # [B, embed_dim]

        return self.classifier(global_features)
