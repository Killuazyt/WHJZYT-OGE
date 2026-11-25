from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import SegformerConfig, SegformerModel

from .boundary import BoundaryDetailRefinement
from .farseg import SceneRelation


ARCHITECTURE = "mit_b2_binary_256_gcp_farseg_scene_boundary_detail_boundary_hr_scene_local-support"
ROOT = Path(__file__).resolve().parents[1]
PRETRAINED = ROOT / "models/mit-b2/pytorch_model.bin"


def encoder_config():
    return SegformerConfig(
        num_channels=3, num_encoder_blocks=4, depths=[3, 4, 6, 3],
        sr_ratios=[8, 4, 2, 1], hidden_sizes=[64, 128, 320, 512],
        patch_sizes=[7, 3, 3, 3], strides=[4, 2, 2, 2],
        num_attention_heads=[1, 2, 5, 8], mlp_ratios=[4, 4, 4, 4],
        hidden_act="gelu", hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        drop_path_rate=0.1, layer_norm_eps=1e-6, reshape_last_stage=True,
        decoder_hidden_size=256, num_labels=1,
    )


class GlobalContextPyramid(nn.Module):
    def __init__(self, original):
        super().__init__()
        channels = original.in_channels
        self.branches = nn.ModuleList(
            nn.Sequential(nn.AdaptiveAvgPool2d(size), nn.Conv2d(channels, 32, 1), nn.GELU())
            for size in (1, 2, 4)
        )
        self.fuse = nn.Conv2d(channels + 96, original.out_channels, 1)
        with torch.no_grad():
            self.fuse.weight[:, :channels].copy_(original.weight)
            self.fuse.bias.copy_(original.bias)

    def forward(self, feature):
        contexts = [resize(branch(feature), feature.shape[-2:]) for branch in self.branches]
        return self.fuse(torch.cat([feature, *contexts], dim=1))


def resize(feature, size):
    return F.interpolate(feature, size=size, mode="bilinear", align_corners=False)


class S2BFieldNet(nn.Module):
    def __init__(self, pretrained=None):
        super().__init__()
        config = encoder_config()
        self.backbone = SegformerModel(config)
        self.projections = nn.ModuleList(nn.Conv2d(channels, 256, 1) for channels in config.hidden_sizes)
        self.fusion = nn.Sequential(
            nn.Conv2d(1024, 256, 1, bias=False), nn.BatchNorm2d(256),
            nn.ReLU(inplace=True), nn.Dropout2d(0.1),
        )
        self.classifier = nn.Conv2d(256, 1, 1)
        if pretrained is not None:
            state = torch.load(pretrained, map_location="cpu", weights_only=True)
            encoder = {name.removeprefix("segformer."): value for name, value in state.items()
                       if name.startswith("segformer.encoder.")}
            self.backbone.load_state_dict(encoder, strict=True)
        self.projections[-1] = GlobalContextPyramid(self.projections[-1])
        self.scene_relation = SceneRelation(512, 256, len(self.projections))
        self.boundary_detail = BoundaryDetailRefinement()

    def forward(self, images, *, boundary_aux=False):
        features = self.backbone(
            pixel_values=images, output_hidden_states=True,
            output_attentions=False, return_dict=True,
        ).hidden_states
        projected = [layer(feature) for layer, feature in zip(self.projections, features, strict=True)]
        scene = F.adaptive_avg_pool2d(features[-1], 1)
        projected = self.scene_relation(scene, projected)
        aligned = [resize(feature, features[0].shape[-2:]) for feature in projected]
        fused = self.fusion(torch.cat(aligned[::-1], dim=1))
        coarse = self.classifier(fused)
        logits, edge, refinement = self.boundary_detail(images, features[0], features[1], coarse, fused)
        size = images.shape[-2:]
        output = resize(logits, size) + resize(refinement, size)
        return (output, edge, coarse) if boundary_aux else output
