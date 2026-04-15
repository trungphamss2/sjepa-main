# Copyright (c) Meta Platforms, Inc. and affiliates.
import torch
import torch.nn as nn

class SkeletonEmbed(nn.Module):
    """
    Skeleton Patch Embedding với Spatial Positional Embedding — đúng bài báo S-JEPA ECCV 2024.

    Quy trình:
      1. Tách từng joint ra: [B, T, 75] → [B, T, 25, 3]
      2. Embed từng joint riêng biệt: Linear(3 → embed_dim)
      3. Cộng Spatial PE (learned, shape [1, 1, 25, embed_dim]) — mạng biết "đây là khớp nào"
      4. Aggregate (mean) qua 25 khớp → [B, T, embed_dim]   — 1 token mỗi frame

    Temporal PE (biết "frame thứ mấy") vẫn được cộng ở VisionTransformer như cũ.
    """
    def __init__(self, input_dim=75, embed_dim=768):
        super().__init__()
        assert input_dim % 3 == 0, "input_dim phải chia hết cho 3 (x,y,z)"
        self.num_joints = input_dim // 3          # 75 // 3 = 25 khớp
        self.embed_dim  = embed_dim

        # Embed từng khớp: 3 tọa độ → embed_dim
        self.joint_proj = nn.Linear(3, embed_dim, bias=True)

        # Spatial PE: learned embedding cho từng khớp (biết "đây là khớp nào")
        # Shape: [1, 1, num_joints, embed_dim] → broadcast trên B và T
        self.spatial_pe = nn.Parameter(
            torch.zeros(1, 1, self.num_joints, embed_dim)
        )
        nn.init.trunc_normal_(self.spatial_pe, std=0.02)

    def forward(self, x):
        # x: [B, T, input_dim]  (input_dim = 75)
        B, T, _ = x.shape

        # 1. Tách joints: [B, T, 75] → [B, T, 25, 3]
        x_joints = x.view(B, T, self.num_joints, 3)

        # 2. Embed từng khớp: [B, T, 25, 3] → [B, T, 25, embed_dim]
        x_emb = self.joint_proj(x_joints)

        # 3. Cộng Spatial PE — mạng biết khớp nào đang ở vị trí nào
        x_emb = x_emb + self.spatial_pe   # broadcast [1,1,25,D] → [B,T,25,D]

        # 4. Aggregate qua 25 khớp → 1 token mỗi frame
        # Mean pooling: [B, T, 25, embed_dim] → [B, T, embed_dim]
        return x_emb.mean(dim=2)

