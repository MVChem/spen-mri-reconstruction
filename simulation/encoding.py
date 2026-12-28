"""Analytic SPEN encoding matrix and its Gaussian-weighted adjoint (InvA).

One row per acquired SPEN line and one column per image pixel along the SPEN
axis. A 180-degree chirp with time-bandwidth product R writes the quadratic
phase a*y^2 with a = -2*pi*R / FOV^2. Line m adds the linear phase k_m*y, so the
stationary point of the total phase moves by one pixel from line to line.
Each entry integrates this phase over a pixel to second order.
"""

import numpy as np


def encoding_matrix(lines, fov_mm=16.0, r_value=120.0, first_line=0.0, gauss_width=0.8):
    """Return (A, InvA) as complex128 arrays of shape (lines, lines).

    first_line places the first stationary point, in pixels from the image edge.
    gauss_width is the relative width of the Gaussian window in InvA.
    """
    fov = fov_mm / 10  # cm
    a = -2 * np.pi * r_value / fov**2  # rad / cm^2
    edges = np.linspace(-fov / 2, fov / 2, lines + 1)
    y = (edges[1:] + edges[:-1]) / 2
    half = np.diff(edges) / 2
    k = -2 * a * np.arange(lines) * fov / lines
    b = -2 * a * (edges[0] + first_line * (edges[1] - edges[0]))

    slope = 2 * a * y + b + k[:, None]  # local phase gradient in each pixel
    u = slope * half
    small = np.abs(u) < 0.01
    safe = np.where(small, 1.0, slope)
    second = 2 * ((u**2 - 2) * np.sin(u) + 2 * u * np.cos(u)) / safe**3
    second = np.where(small, 2 * half**3 * (1 / 3 - u**2 / 10 + u**4 / 168), second)
    phase = a * y**2 + (b + k[:, None]) * y
    encoding = np.exp(1j * phase) * (2 * half * np.sinc(u / np.pi) + 1j * a * second)

    stationary = -(b + k) / (2 * a)
    distance = (stationary[:, None] - y) * lines / fov
    width = gauss_width * np.pi * lines**2 / abs(a * fov**2)
    inva = (encoding * np.exp(-(distance**2) / (2 * width**2))).conj().T
    return encoding, inva


def spen_matrices(lines=96, fov_mm=16.0, r_value=120.0):
    """The four matrices expected by the reconstruction, as complex64.

    encoding   forward matrix scaled to unit spectral norm
    inva       approximate inverse for all lines
    odd, even  half-resolution decoders for acquired rows 0, 2, ... and 1, 3, ...
    """
    if lines % 2:
        raise ValueError("The number of SPEN lines must be even")
    encoding, inva = encoding_matrix(lines, fov_mm, r_value)
    _, odd = encoding_matrix(lines // 2, fov_mm, r_value)
    _, even = encoding_matrix(lines // 2, fov_mm, r_value, first_line=0.5)
    matrices = {
        "encoding": encoding / np.linalg.norm(encoding, 2),
        "inva": inva,
        "odd": odd,
        "even": even,
    }
    return {name: value.astype(np.complex64) for name, value in matrices.items()}
