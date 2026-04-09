# Copyright (c) Meta Platforms, Inc. and affiliates.
import torch.nn as nn

class SkeletonEmbed(nn.Module):
    """
    Project 1D Skeleton data (N_joints * 3) into Embedding Space.
    Default for NTU: 25 joints * 3 = 75 dims.
    """
    def __init__(self, input_dim=75, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)
    def forward(self, x):
        return self.proj(x)
