import torch
from torch import nn
from torch.nn import functional as F


class DetailResidual(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
        )
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)

    def forward(self, feature):
        return F.gelu(self.body(feature) + self.skip(feature))


class BoundaryHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.d = nn.Conv2d(32, 32, 1)
        self.p1 = nn.Conv2d(64, 32, 1)
        self.p2 = nn.Conv2d(128, 16, 1)
        self.head = nn.Sequential(
            nn.Conv2d(80, 64, 3, padding=1), nn.GELU(),
            nn.Conv2d(64, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1),
        )

    def forward(self, detail, f1, f2):
        def align(feature):
            return F.interpolate(feature, size=detail.shape[-2:], mode="bilinear", align_corners=False)

        inputs = torch.cat([self.d(detail), align(self.p1(f1)), align(self.p2(f2))], dim=1)
        features = self.head[:-1](inputs)
        return self.head[-1](features), features


class HalfResolutionRefinement(nn.Module):
    def __init__(self):
        super().__init__()
        self.semantic = nn.Conv2d(256, 16, 1, bias=False)
        self.residual = nn.Sequential(
            nn.Conv2d(81, 16, 1), nn.GELU(), nn.Conv2d(16, 16, 3, padding=1), nn.GELU(),
            nn.Conv2d(16, 1, 1, bias=False),
        )
        nn.init.normal_(self.residual[-1].weight, std=1e-3)

    def forward(self, semantic, detail, boundary, quarter_logits):
        size = detail.shape[-2:]
        semantics = F.interpolate(self.semantic(semantic), size=size, mode="bilinear", align_corners=False)
        coarse = F.interpolate(quarter_logits, size=size, mode="bilinear", align_corners=False)
        return self.residual(torch.cat((semantics, detail, boundary, coarse), dim=1))


class BoundaryDetailRefinement(nn.Module):
    def __init__(self):
        super().__init__()
        detail = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
            DetailResidual(64, 96), DetailResidual(96, 96), nn.Conv2d(96, 256, 1, bias=False),
        )
        self.half_detail = detail[:3]
        self.quarter_detail = detail[3:]
        self.boundary = BoundaryHead()
        self.correction = nn.Conv2d(256, 1, 1, bias=False)
        nn.init.normal_(self.correction.weight, std=1e-3)
        self.high_resolution = HalfResolutionRefinement()

    def forward(self, image, f1, f2, coarse, semantic):
        half = self.half_detail(image)
        delta = self.correction(self.quarter_detail(half))
        edge, features = self.boundary(half, f1, f2)
        boundary = F.interpolate(edge.float().sigmoid(), size=coarse.shape[-2:], mode="area")
        logits = coarse + (0.5 + boundary).to(coarse.dtype) * delta
        return logits, edge, self.high_resolution(semantic, half, features, logits)


@torch.no_grad()
def soft_target(mask, size):
    mask = mask[:, None].float()
    inner_edge = mask + F.max_pool2d(-F.pad(mask, (1, 1, 1, 1), mode="replicate"), 3, 1)
    distance = torch.where(inner_edge > 0, 0., 10000.)
    height, width = mask.shape[-2:]
    radius = 6
    for padding, length in (((radius, radius, 0, 0), width), ((0, 0, radius, radius), height)):
        horizontal = padding[0] > 0
        extended = F.pad(distance, padding, value=10000.)
        for offset in range(-radius, radius + 1):
            start = offset + radius
            shifted = extended[..., start:start + length] if horizontal else extended[..., start:start + length, :]
            distance = torch.minimum(distance, shifted + offset**2)
    target = torch.where(distance <= radius**2, torch.exp(-distance / 8.), 0.)
    return F.interpolate(target, size=size, mode="area")[:, 0]
