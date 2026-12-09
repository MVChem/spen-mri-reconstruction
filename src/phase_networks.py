"""The 1,801 + 132 parameter phase networks and measurement helpers."""
import torch
from torch import nn
from torch.nn import functional as F


class RobustTinyPhaseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 40), nn.Tanh(),
                                 nn.Linear(40, 40), nn.Tanh(), nn.Linear(40, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        assert sum(p.numel() for p in self.parameters()) == 1801 < 2000

    def forward(self, coords, coarse_shape, shape):
        value = self.net(coords).reshape(1, 1, *coarse_shape)
        return F.interpolate(value, size=shape, mode='bilinear', align_corners=True)[0, 0]


def correct_even_rows(raw, phase):
    result = raw.clone()
    result[:, :, 1::2] *= torch.exp(-1j * phase)[None, None]
    return result


class CoilPhaseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 8),
                                 nn.Tanh(), nn.Linear(8, 4))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        assert sum(p.numel() for p in self.parameters()) == 132

    def forward(self, coords, shape):
        return self.net(coords).reshape(*shape, 4).permute(2, 0, 1)


def smooth_pe(value, sigma):
    r = max(1, int(3 * sigma + .5))
    x = torch.arange(-r, r + 1, device=value.device, dtype=value.real.dtype)
    kernel = torch.exp(-.5 * (x / sigma).square()); kernel /= kernel.sum()
    channels = torch.cat([value.real, value.imag], 0)[:, None]
    result = F.conv2d(F.pad(channels, (0, 0, r, r), mode='replicate'), kernel.reshape(1, 1, -1, 1))[:, 0]
    real, imag = result.chunk(2)
    return torch.complex(real, imag)


def pad_inactive_receivers(observation, magnitudes):
    if torch.is_complex(magnitudes): raise ValueError('Only real sensitivity magnitudes are permitted')
    if observation.shape[1] not in [1,4]: raise ValueError('Expected one or four physical coils')
    if observation.shape[1]==4:return observation,magnitudes
    shape=list(observation.shape);shape[1]=3
    y=torch.cat([observation,torch.zeros(shape,device=observation.device,dtype=observation.dtype)],1)
    a=torch.cat([magnitudes,torch.zeros(shape,device=magnitudes.device,dtype=magnitudes.dtype)],1)
    return y,a
