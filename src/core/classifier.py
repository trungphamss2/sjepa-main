import torch
import torch.nn as nn
from src.core.vision_transformer import vit_base

class NTUActionClassifier(nn.Module):
    def __init__(self, pretrained_path=None, num_frames=120, skel_input_dim=75, num_classes=120):
        super().__init__()
        
        # 1. Base Encoder (S-JEPA ViT)
        self.encoder = vit_base(
            num_frames=num_frames, 
            skel_input_dim=skel_input_dim
        )
        
        # 2. Load Pre-trained weights if available
        if pretrained_path is not None:
             print(f"Loading Pre-trained weights from {pretrained_path}...")
             self.encoder.load_state_dict(torch.load(pretrained_path, map_location='cpu'), strict=False)
            
        # 3. Projection Head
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
            x = x.view(-1, x.size(2), x.size(3)) # [B*2, T, 75]
            
        # features: [B*2, T, D]
        features = self.encoder(x)
        
        # Average Pooling across Time -> [B*2, 384]
        global_features = torch.mean(features, dim=1)
        
        # 2. Subject Feature Pooling (Max Pooling dọc theo 2 bodies)
        if is_multi_subject:
            global_features = global_features.view(B, 2, -1)   # [B, 2, 384]
            global_features = global_features.max(dim=1)[0]    # [B, 384] (Bất biến thứ tự)
            
        return self.classifier(global_features)
