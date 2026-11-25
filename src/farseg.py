
from torch import nn
from torch.nn import functional as F


class SceneRelation(nn.Module):
    def __init__(self, scene_channels, width, levels):
        super().__init__()

        def encode_pixels():
            return nn.Sequential(nn.Conv2d(width, width, 1), nn.BatchNorm2d(width), nn.ReLU(inplace=True))

        self.scene_encoder = nn.ModuleList(
            nn.Sequential(nn.Conv2d(scene_channels, width, 1), nn.ReLU(inplace=True), nn.Conv2d(width, width, 1))
            for _ in range(levels)
        )
        self.content_encoders = nn.ModuleList(encode_pixels() for _ in range(levels))
        self.feature_reencoders = nn.ModuleList(encode_pixels() for _ in range(levels))

    def forward(self, scene, features):
        refined = []
        scales = zip(features, self.scene_encoder, self.content_encoders, self.feature_reencoders, strict=True)
        for level, (feature, embed, content, value) in enumerate(scales):
            context, local = embed(scene), content(feature)
            logits = (context * local).sum(dim=1, keepdim=True)
            encoded = value(feature)
            relation = logits.sigmoid().to(encoded.dtype)
            if level == 1:
                gate = relation.float()
                neighbors = F.avg_pool2d(gate, 3, stride=1, padding=1, count_include_pad=False)
                relation = (gate + 0.25 * (neighbors - gate).clamp_min(0)).to(encoded.dtype)
            refined.append(relation * encoded)
        return refined
