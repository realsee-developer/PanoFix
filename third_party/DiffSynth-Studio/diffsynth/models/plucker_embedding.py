import torch
import torch.nn as nn
import numpy as np
import os


def convert_path_to_cam(image_path):
    """Convert image path to corresponding .cam file path"""
    dirname = os.path.dirname(image_path)
    basename = os.path.basename(image_path)
    frame_id = basename[:8]
    new_dir = dirname.rsplit("/obj_render_pano", 1)[0]
    return os.path.join(new_dir, f"{frame_id}.cam")


def read_cam_file(cam_path):
    """Read .cam file and return R_w2c, t"""
    with open(cam_path, "r") as f:
        params = [float(p) for p in f.read().strip().split()]
    if len(params) != 12:
        raise ValueError(f".cam must have 12 values, got {len(params)}")
    t = np.array(params[0:3])
    R_w2c = np.array(params[3:12]).reshape(3, 3)
    return R_w2c, t


def equirect_to_ray(H, W):
    """Generate ray directions for equirectangular projection"""
    f = W / (2 * np.pi)
    cx, cy = W / 2, H / 2
    y, x = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    u, v = (x - cx) / f, (y - cy) / f
    lon, lat = u, v
    X = np.cos(lat) * np.sin(lon)
    Y = -np.sin(lat)
    Z = np.cos(lat) * np.cos(lon)
    return np.stack([X, Y, Z], axis=-1)


def generate_plucker_map(cam_path, H=1024, W=2048):
    """Generate Plücker coordinates [H, W, 6] from .cam file"""
    R_w2c, t = read_cam_file(cam_path)
    C = -R_w2c.T @ t
    R_c2w = R_w2c.T

    rays_d_cam = equirect_to_ray(H, W)
    rays_d_world = (R_c2w @ rays_d_cam.reshape(-1, 3).T).T.reshape(H, W, 3)
    rays_d_world = np.rot90(rays_d_world, k=2)
    rays_d_world = np.flipud(rays_d_world)

    rays_o_world = np.full((H, W, 3), C)
    m = np.cross(rays_o_world, rays_d_world, axis=-1)
    plucker = np.concatenate([rays_d_world, m], axis=-1)
    return torch.from_numpy(plucker).float()


class PluckerEmbedding(nn.Module):
    """Detachable Plücker embedding module that downsamples ray maps to latent space"""

    def __init__(self, latent_channels=16, hidden_dim=64):
        super().__init__()
        # 6 channels (3 direction + 3 moment) -> latent_channels
        self.proj = nn.Sequential(
            nn.Conv2d(6, hidden_dim, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, latent_channels, 1)
        )

    def forward(self, plucker_map):
        """
        Args:
            plucker_map: [B, 6, H, W] in image space
        Returns:
            [B, C, H//16, W//16] to match FLUX.2 VAE latent space
        """
        # Downsample to latent resolution (1024->64, 2048->128)
        x = torch.nn.functional.interpolate(
            plucker_map,
            scale_factor=1/16,
            mode='bilinear',
            align_corners=False
        )
        return self.proj(x)

    def load_from_image_path(self, image_path, device='cuda'):
        """Load Plücker map from image path (finds corresponding .cam file)"""
        import os
        cam_path = convert_path_to_cam(image_path)
        if not os.path.exists(cam_path):
            raise FileNotFoundError(f"Cam file not found: {cam_path}")
        plucker = generate_plucker_map(cam_path)  # [H, W, 6]
        return plucker.permute(2, 0, 1).unsqueeze(0).to(device)  # [1, 6, H, W]
