"""DP3 PointNet and ResNet-18 observation encoders."""

import torch
from torch import nn


@torch.no_grad()
def farthest_points(points, count):
    """Deterministic FPS, with PyTorch3D acceleration when available on CUDA."""
    if points.shape[1] < count:
        raise ValueError(f"Need at least {count} points, got {points.shape[1]}")
    if points.is_cuda:
        try:
            from pytorch3d.ops import sample_farthest_points
        except ImportError:
            pass
        else:
            return sample_farthest_points(points, K=count, random_start_point=False)[0]
    b, n, _ = points.shape
    indices = torch.empty(b, count, dtype=torch.long, device=points.device)
    distances = points.new_full((b, n), float("inf"))
    farthest = torch.zeros(b, dtype=torch.long, device=points.device)
    rows = torch.arange(b, device=points.device)
    for i in range(count):
        indices[:, i] = farthest
        center = points[rows, farthest].unsqueeze(1)
        distances = torch.minimum(distances, (points - center).square().sum(-1))
        farthest = distances.argmax(-1)
    return points[rows[:, None], indices]


class PointCloudEncoder(nn.Module):
    """ManiFlow/DP3's XYZ PointNet (64,128,256 -> 128) plus a 64-D state MLP."""
    def __init__(self, state_dim, n_obs_steps=2, num_tokens=64):
        super().__init__()
        self.num_tokens = num_tokens
        self.output_dim = 192
        self.output_tokens = n_obs_steps * num_tokens
        layers = []
        previous = 3
        for dim in (64, 128, 256):
            layers.extend((nn.Linear(previous, dim), nn.LayerNorm(dim), nn.ReLU()))
            previous = dim
        self.point_mlp = nn.Sequential(*layers)
        self.point_projection = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128))
        self.state_mlp = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU(), nn.Linear(64, 64))

    def forward(self, obs):
        points = obs["point_cloud"][..., :3]
        if "imagin_robot" in obs:
            points = torch.cat((points, obs["imagin_robot"][..., :3]), dim=2)
        b, t, n, _ = points.shape
        points = points.reshape(b * t, n, 3)
        if self.num_tokens > 1:
            points = farthest_points(points, self.num_tokens)
        features = self.point_mlp(points)
        if self.num_tokens == 1:
            features = features.max(dim=1, keepdim=True).values
        features = self.point_projection(features)
        state = self.state_mlp(obs["agent_pos"].reshape(b * t, -1))
        features = torch.cat((features, state[:, None].expand(-1, self.num_tokens, -1)), dim=-1)
        return features.reshape(b, t * self.num_tokens, self.output_dim)


class ImageEncoder(nn.Module):
    def __init__(self, state_dim, n_obs_steps=2):
        super().__init__()
        from torchvision.models import resnet18
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Identity()
        self._replace_batch_norm(self.backbone)
        self.output_dim = n_obs_steps * (512 + state_dim)
        self.output_tokens = 1
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

    @classmethod
    def _replace_batch_norm(cls, module):
        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                setattr(module, name, nn.GroupNorm(child.num_features // 16, child.num_features))
            else:
                cls._replace_batch_norm(child)

    def forward(self, obs):
        image = obs["image"]
        b, t = image.shape[:2]
        image = image.flatten(0, 1)
        visual = self.backbone((image - self.image_mean) / self.image_std).reshape(b, t, -1)
        # Retained TimmObsEncoder order: both RGB features, then both raw states.
        return torch.cat((visual.flatten(1), obs["agent_pos"].flatten(1)), dim=-1).unsqueeze(1)


def augment_images(images, crop_ratio=0.95, rotation=5.0,
                   brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08):
    """Use the same augmentation for both history frames and both EMA branches."""
    from torchvision.transforms import functional as TF
    from torchvision.transforms import ColorJitter
    jitter = ColorJitter(brightness, contrast, saturation, hue)
    augmented = []
    for frames in images:
        height, width = frames.shape[-2:]
        crop_size = int(min(height, width) * crop_ratio)
        top = torch.randint(height - crop_size + 1, ()).item()
        left = torch.randint(width - crop_size + 1, ()).item()
        frames = TF.resized_crop(frames, top, left, crop_size, crop_size, [height, width], antialias=True)
        angle = (torch.rand(()).item() * 2 - 1) * rotation
        frames = TF.rotate(frames, angle)
        frames = jitter(frames)
        augmented.append(frames)
    return torch.stack(augmented)
