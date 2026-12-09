"""Frozen EDM magnitude prior and noise schedule."""
import json

from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F
from .unet import TinyUNet


class EDMPrior(nn.Module):
    img_resolution = 96
    img_channels = 1
    sigma_min = 0.002
    sigma_max = 80.0

    def __init__(self, base_ch=32, dropout=0.05, sigma_data=0.5):
        super().__init__()
        self.config = dict(base_ch=base_ch, dropout=dropout, sigma_data=sigma_data)
        self.sigma_data = sigma_data
        self.net = TinyUNet(base_ch=base_ch, dropout=dropout)
        nn.init.zeros_(self.net.out[-1].weight)
        nn.init.zeros_(self.net.out[-1].bias)

    def forward(self, x, sigma):
        x = x.float()
        sigma = torch.as_tensor(sigma, device=x.device, dtype=torch.float32).reshape(-1, 1, 1, 1)
        sigma = sigma.expand(x.shape[0], 1, 1, 1).clamp_min(1e-6)
        sd = self.sigma_data
        c_skip = sd**2 / (sigma.square() + sd**2)
        c_out = sigma * sd / (sigma.square() + sd**2).sqrt()
        c_in = (sigma.square() + sd**2).rsqrt()
        # Fixed frequency scaling for the inherited discrete-time sinusoidal encoder.
        labels = 250.0 * sigma.log().flatten()
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            residual = self.net(c_in * x, labels)
        return c_skip * x + c_out * residual.float()

    def round_sigma(self, sigma):
        return torch.as_tensor(sigma)


def sigma_schedule(steps=64, sigma_max=80., sigma_min=0.002, device='cpu'):
    if steps < 2 or not 0 < sigma_min < sigma_max:
        raise ValueError('Require steps >= 2 and 0 < sigma_min < sigma_max')
    ramp = torch.linspace(0, 1, steps, device=device, dtype=torch.float64)
    sigmas = (sigma_max**(1/7) + ramp * (sigma_min**(1/7) - sigma_max**(1/7)))**7
    return torch.cat([sigmas, sigmas.new_zeros(1)]).float()


class AttentionResidual(nn.Module):
    def __init__(self,block,channels,heads=8):
        super().__init__();self.block=block;self.heads=heads
        self.norm=nn.GroupNorm(8,channels)
        self.qkv=nn.Conv2d(channels,channels*3,1)
        self.proj=nn.Conv2d(channels,channels,1)
        nn.init.zeros_(self.proj.weight);nn.init.zeros_(self.proj.bias)

    def forward(self,x,embedding):
        x=self.block(x,embedding);b,c,h,w=x.shape
        qkv=self.qkv(self.norm(x)).reshape(b,3,self.heads,c//self.heads,h*w)
        q,k,v=[a.transpose(-1,-2) for a in qkv.unbind(1)]
        out=F.scaled_dot_product_attention(q,k,v).transpose(-1,-2).reshape(b,c,h,w)
        return x+self.proj(out)


class StrongPrior(EDMPrior):
    def __init__(self,base_ch=64,dropout=.10,sigma_data=.5,residual_blocks=2,attention=True):
        nn.Module.__init__(self)
        self.config=dict(base_ch=base_ch,dropout=dropout,sigma_data=sigma_data,
                         residual_blocks=residual_blocks,attention=attention)
        self.sigma_data=sigma_data
        self.net=TinyUNet(base_ch=base_ch,dropout=dropout,residual_blocks=residual_blocks)
        if attention:self.net.mid2=AttentionResidual(self.net.mid2,base_ch*4)
        nn.init.zeros_(self.net.out[-1].weight);nn.init.zeros_(self.net.out[-1].bias)


def load_strong_prior(path, device='cuda'):
    with safe_open(path, framework='pt', device='cpu') as checkpoint:
        metadata = checkpoint.metadata()
        model_config = json.loads(metadata['model_config'])
        state_dict = {key: checkpoint.get_tensor(key) for key in checkpoint.keys()}
        net = StrongPrior(**model_config).to(device)
        net.load_state_dict(state_dict)
    net.eval().requires_grad_(False)
    return net, metadata
