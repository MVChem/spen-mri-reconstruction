"""Receiver fields, forward encoding and noise for the SPEN simulations."""

import math

import torch


def receiver_fields(height, width, seed, receivers=4):
    """Complex receiver fields including a smooth object phase, unit root sum of squares.

    Each receiver has a Gaussian amplitude centered on a ring and a smooth phase.
    The seeded generator perturbs its gain and adds a random constant and
    linear phase. Returns a complex64 tensor of shape (receivers, height, width).
    """
    generator = torch.Generator().manual_seed(seed)
    y = torch.linspace(-1, 1, height)
    x = torch.linspace(-1, 1, width)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    fields = []
    for i in range(receivers):
        angle = 2 * math.pi * i / receivers
        cos, sin = math.cos(angle), math.sin(angle)
        amplitude = torch.exp(-((xx - 0.6 * cos) ** 2 + (yy - 0.6 * sin) ** 2) / 1.8)
        phase = 0.7 * (xx * cos + yy * sin + 0.3 * xx * yy) + 0.2 * angle
        fields.append(amplitude * torch.exp(1j * phase))
    fields = torch.stack(fields)
    fields = fields / fields.abs().square().sum(0, keepdim=True).sqrt()
    c = 0.5 * torch.randn(receivers, 3, generator=generator)
    phase = c[:, 0, None, None] + c[:, 1, None, None] * xx + c[:, 2, None, None] * yy
    gain = torch.exp(0.2 * torch.randn(receivers, 1, 1, generator=generator))
    fields = fields * gain * torch.exp(1j * phase)
    return fields / fields.abs().square().sum(0, keepdim=True).sqrt()


def encode(images, encoding, fields):
    """Noise-free measurements y_c = A (S_c m) for magnitudes m in [0, 1].

    images (N, H, W), encoding (M, H), fields (C, H, W). Output (N, C, M, W).
    The readout axis is already in image space.
    """
    return torch.einsum("mh,nchw->ncmw", encoding, fields[None] * images[:, None])


def add_noise(measurements, sigma, seed):
    """Add independent Gaussian noise with standard deviation sigma per component."""
    generator = torch.Generator().manual_seed(seed)
    real = torch.randn(measurements.shape, generator=generator)
    imaginary = torch.randn(measurements.shape, generator=generator)
    return measurements + sigma * (real + 1j * imaginary)


def starting_noise(count, height, width, seed):
    """Initial sampler state at the largest noise level, sigma = 80."""
    generator = torch.Generator().manual_seed(seed)
    return 80.0 * torch.randn(count, 1, height, width, generator=generator)
