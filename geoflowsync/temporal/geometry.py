"""Pure math and image operators for GeoFlowSync-GS v1.

This module has no dataset, truth, optimizer, or renderer access.  Keeping the
warp semantics here makes the CUDA Gate test the same operations as training.
"""

import math

import torch
import torch.nn.functional as F


FEATURE_HEIGHT = 120
FEATURE_WIDTH = 160
STRIDES = (1, 2, 4)
DYNAMIC_FRACTION = 0.30
ALPHA_MIN = 0.05
CYCLE_MAX_PIXELS = 1.5
DEPTH_RELATIVE_MAX = 0.05
CHARBONNIER_EPS = 1.0e-3
MIN_DYNAMIC_PIXELS = 128
MIN_DYNAMIC_FRACTION = 0.005


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def data_bound(side_lengths, h_max=max(STRIDES)):
    require(side_lengths, "Empty side-length manifest")
    bounds = []
    for length in side_lengths:
        require(isinstance(length, int) and length > 0,
                f"Invalid side length: {length}")
        bounds.append((length - math.ceil(length / 2) - 2 * h_max) // 2)
    bound = min(bounds)
    require(bound > h_max, f"Degenerate data-derived bound: {bound}")
    return bound


def common_center_ordinals(side_length, bound, h_max=max(STRIDES)):
    first = bound
    last = side_length - 1 - bound - h_max
    require(first <= last, "No common centers")
    centers = list(range(first, last + 1))
    require(len(centers) >= math.ceil(side_length / 2),
            "Common centers do not preserve half of the side")
    return centers


def physical_delta(raw, bound):
    require(torch.is_tensor(raw) and raw.numel() == 1,
            "Clock raw must be one tensor scalar")
    return float(bound) * torch.tanh(raw / float(bound))


def exact_project(points, full_projection, height, width):
    """Match CUDA transformPoint4x4 plus ndc2Pix exactly.

    Repository matrices use row-vector convention: homogeneous points are
    multiplied on the left by ``view @ projection``.
    """
    require(points.ndim == 2 and points.shape[1] == 3, "Invalid point shape")
    require(tuple(full_projection.shape) == (4, 4), "Invalid projection shape")
    ones = torch.ones_like(points[:, :1])
    clip = torch.cat((points, ones), dim=1) @ full_projection
    w = clip[:, 3]
    safe_w = torch.where(w.abs() > 1.0e-8, w, torch.ones_like(w))
    ndc = clip[:, :3] / safe_w[:, None]
    x = ((ndc[:, 0] + 1.0) * float(width) - 1.0) * 0.5
    y = ((ndc[:, 1] + 1.0) * float(height) - 1.0) * 0.5
    pixels = torch.stack((x, y), dim=1)
    valid = (w > 1.0e-8) & torch.isfinite(pixels).all(dim=1)
    return pixels, ndc[:, 2], valid


def pixel_grid(height, width, device, dtype):
    ys = torch.arange(height, device=device, dtype=dtype)
    xs = torch.arange(width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((xx, yy), dim=-1)


def backward_sample(source, target_to_source_flow, mode="bilinear"):
    """Sample ``source`` at q + target-to-source flow(q).

    Both tensors use pixel units.  The returned validity mask is independent
    of image content and has shape ``1 x H x W``.
    """
    require(source.ndim == 3, "Source must be CHW")
    require(target_to_source_flow.ndim == 3
            and target_to_source_flow.shape[0] == 2,
            "Flow must be 2HW")
    _, height, width = source.shape
    require(tuple(target_to_source_flow.shape[1:]) == (height, width),
            "Source/flow size mismatch")
    base = pixel_grid(height, width, source.device, source.dtype)
    coords = base + target_to_source_flow.permute(1, 2, 0)
    valid = ((coords[..., 0] >= 0.0) & (coords[..., 0] <= width - 1.0)
             & (coords[..., 1] >= 0.0) & (coords[..., 1] <= height - 1.0))
    norm_x = 2.0 * (coords[..., 0] + 0.5) / float(width) - 1.0
    norm_y = 2.0 * (coords[..., 1] + 0.5) / float(height) - 1.0
    grid = torch.stack((norm_x, norm_y), dim=-1).unsqueeze(0)
    sampled = F.grid_sample(
        source.unsqueeze(0), grid, mode=mode, padding_mode="zeros",
        align_corners=False)[0]
    return sampled, valid.unsqueeze(0)


def _gray(image):
    require(image.ndim == 3, "Image must be CHW")
    if image.shape[0] == 3:
        gray = (0.299 * image[0:1] + 0.587 * image[1:2]
                + 0.114 * image[2:3])
    else:
        gray = image.mean(dim=0, keepdim=True)
    return F.interpolate(
        gray.unsqueeze(0), size=(FEATURE_HEIGHT, FEATURE_WIDTH),
        mode="bilinear", align_corners=False)[0]


def raw_feature_groups(image):
    gray = _gray(image)
    padded = F.pad(gray.unsqueeze(0), (1, 1, 1, 1), mode="replicate")[0]
    center = padded[:, 1:-1, 1:-1]
    census = []
    for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                   (0, 1), (1, -1), (1, 0), (1, 1)):
        neighbor = padded[:, 1 + dy:1 + dy + FEATURE_HEIGHT,
                          1 + dx:1 + dx + FEATURE_WIDTH]
        census.append(torch.tanh((neighbor - center) / 0.03))
    census = torch.cat(census, dim=0)
    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=gray.device, dtype=gray.dtype).reshape(1, 1, 3, 3) / 8.0
    sobel_y = sobel_x.transpose(2, 3)
    gx = F.conv2d(gray.unsqueeze(0), sobel_x, padding=1)[0]
    gy = F.conv2d(gray.unsqueeze(0), sobel_y, padding=1)[0]
    magnitude = torch.sqrt(gx.square() + gy.square() + 1.0e-6)
    gradients = torch.cat((gx / magnitude, gy / magnitude), dim=0)
    groups = {"intensity": gray, "census": census, "gradient": gradients}
    require(all(torch.isfinite(value).all() for value in groups.values()),
            "Non-finite Thermal feature")
    return groups


def feature_statistics(group_sequence):
    require(group_sequence, "Empty feature sequence")
    names = tuple(group_sequence[0])
    stats = {}
    for name in names:
        channels = group_sequence[0][name].shape[0]
        sum_value = torch.zeros(channels, dtype=torch.float64)
        sum_square = torch.zeros(channels, dtype=torch.float64)
        count = 0
        for groups in group_sequence:
            value = groups[name].detach().cpu().to(torch.float64)
            require(value.shape[0] == channels, "Feature channel mismatch")
            flat = value.reshape(channels, -1)
            sum_value += flat.sum(dim=1)
            sum_square += flat.square().sum(dim=1)
            count += flat.shape[1]
        mean = sum_value / count
        variance = (sum_square / count - mean.square()).clamp_min(1.0e-8)
        stats[name] = {"mean": mean.to(torch.float32),
                       "std": variance.sqrt().to(torch.float32)}
    return stats


def standardize_groups(groups, stats):
    result = {}
    require(set(groups) == set(stats), "Feature/stat group mismatch")
    for name, value in groups.items():
        mean = stats[name]["mean"].to(value.device, value.dtype)[:, None, None]
        std = stats[name]["std"].to(value.device, value.dtype)[:, None, None]
        result[name] = (value - mean) / std
    return result


def confidence_mask(current_alpha, other_alpha, current_to_other_flow,
                    other_to_current_flow, predicted_other_depth,
                    other_depth):
    """Detached source-domain confidence for one transport direction."""
    sampled_alpha, in_bounds = backward_sample(
        other_alpha, current_to_other_flow)
    sampled_reverse, reverse_bounds = backward_sample(
        other_to_current_flow, current_to_other_flow)
    sampled_depth, depth_bounds = backward_sample(
        other_depth, current_to_other_flow)
    cycle = torch.linalg.vector_norm(
        current_to_other_flow + sampled_reverse, dim=0, keepdim=True)
    depth_scale = torch.maximum(
        predicted_other_depth.abs(), sampled_depth.abs()).clamp_min(1.0e-3)
    depth_relative = (predicted_other_depth - sampled_depth).abs() / depth_scale
    mask = ((current_alpha >= ALPHA_MIN)
            & (sampled_alpha >= ALPHA_MIN)
            & in_bounds & reverse_bounds & depth_bounds
            & (cycle <= CYCLE_MAX_PIXELS)
            & (depth_relative <= DEPTH_RELATIVE_MAX))
    return mask.detach(), {
        "valid_pixels": int(mask.sum().item()),
        "cycle_mean": float(cycle[mask].mean().item()) if bool(mask.any()) else math.inf,
        "depth_relative_mean": (
            float(depth_relative[mask].mean().item()) if bool(mask.any())
            else math.inf),
    }


def transport_group_losses(source_groups, target_groups, target_to_source_flow,
                           target_mask):
    require(set(source_groups) == set(target_groups), "Feature-group mismatch")
    valid_pixels = int(target_mask.sum().item())
    height, width = target_mask.shape[-2:]
    minimum = max(MIN_DYNAMIC_PIXELS,
                  math.ceil(MIN_DYNAMIC_FRACTION * height * width))
    require(valid_pixels >= minimum,
            f"Insufficient fixed dynamic support: {valid_pixels} < {minimum}")
    denominator = target_mask.sum().to(torch.float32)
    losses = {}
    for name in sorted(source_groups):
        warped, in_bounds = backward_sample(
            source_groups[name], target_to_source_flow)
        mask = target_mask & in_bounds
        require(int(mask.sum().item()) == valid_pixels,
                "Confidence mask contains out-of-bounds pixels")
        residual = warped - target_groups[name]
        robust = torch.sqrt(residual.square() + CHARBONNIER_EPS ** 2)
        losses[name] = ((robust * mask).sum()
                        / (denominator * residual.shape[0]))
    total = torch.stack(tuple(losses.values())).mean()
    require(bool(torch.isfinite(total)), "Non-finite transport loss")
    return total, losses
