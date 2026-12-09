"""Bounded phase refinement shared by the final sampler."""
from copy import deepcopy
from dataclasses import dataclass
import torch
from .phase_networks import CoilPhaseNet, RobustTinyPhaseNet
from .operators import SpenMagnitudeOperator


@dataclass
class IterativePhaseConfig:
    learning_rate: float = .0001
    updates_per_step: int = 2
    update_every: int = 3
    update_sigma_max: float = .5
    trust_weight: float = .05
    max_weighted_phase_change: float = .05


class ForwardPhaseRefiner:
    def __init__(self, encoding, magnitudes, observation, correction_state, field_state, config):
        if torch.is_complex(magnitudes): raise ValueError('Sensitivity input must contain magnitudes only')
        if config.update_every < 1 or config.updates_per_step < 0:
            raise ValueError('Update interval must be positive and update count nonnegative')
        self.a, self.magnitudes, self.y, self.config = encoding, magnitudes, observation.detach(), config
        h, w = observation.shape[-2:]
        self.shape = h, w
        self.coarse = tuple(correction_state['coarse_shape'])
        devices = [observation.device.index] if observation.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            self.correction = RobustTinyPhaseNet().to(observation.device)
            self.fields = CoilPhaseNet().to(observation.device)
        self.correction.load_state_dict(correction_state['state_dict'])
        self.fields.load_state_dict(field_state['state_dict'])
        def coords(shape):
            yy, xx = torch.meshgrid(torch.linspace(-1, 1, shape[0], device=observation.device),
                                   torch.linspace(-1, 1, shape[1], device=observation.device), indexing='ij')
            return torch.stack([xx, yy], -1).reshape(-1, 2)
        self.correction_coords, self.field_coords = coords(self.coarse), coords(self.shape)
        self.parameters = list(self.correction.parameters()) + list(self.fields.parameters())
        assert sum(p.numel() for p in self.parameters) == 1933 < 2000
        self.optimizer = torch.optim.Adam(self.parameters, lr=config.learning_rate)
        self.train_ro = torch.arange(w, device=observation.device) % 5 != 0
        self.scale = observation.abs().square().mean().clamp_min(1e-12)
        with torch.no_grad(): self.initial_correction, self.initial_fields = [v.detach().clone() for v in self.phase()]
        self.accepted, self.attempted = 0, 0

    def phase(self):
        return (self.correction(self.correction_coords, self.coarse, (self.shape[0] // 2, self.shape[1])),
                self.fields(self.field_coords, self.shape))

    def operator(self):
        with torch.no_grad():
            correction, phase = self.phase()
            fields = self.magnitudes * torch.exp(1j * phase[None])
            corrected = self.y.clone(); corrected[:, :, 1::2] *= torch.exp(-1j * correction)[None, None]
        return SpenMagnitudeOperator(self.a, fields), corrected

    def objective(self, denoised):
        correction, phase = self.phase()
        magnitude = (denoised.detach().clamp(-1, 1) + 1) / 2
        image = self.magnitudes * torch.exp(1j * phase[None]) * magnitude
        prediction = torch.einsum('ij,bcjw->bciw', self.a, image)
        full_phase = torch.stack([torch.zeros_like(correction), correction], 1).reshape(*self.shape)
        prediction = prediction * torch.exp(1j * full_phase)[None, None]
        error = (prediction - self.y).abs().square()
        train = error[..., self.train_ro].mean() / self.scale
        heldout = error[..., ~self.train_ro].mean() / self.scale
        correction_energy = self.y[:, :, 1::2].abs().square().sum((0, 1))
        field_energy = self.magnitudes.square() * magnitude.square()
        dc = torch.angle(torch.exp(1j * (correction - self.initial_correction)))
        df = torch.angle(torch.exp(1j * (phase - self.initial_fields)))
        change = ((correction_energy * dc.square()).sum() / correction_energy.sum().clamp_min(1e-12)
                  + (field_energy * df[None].square()).sum() / field_energy.sum().clamp_min(1e-12))
        penalty = self.config.trust_weight * change
        return train + penalty, heldout + penalty, change.sqrt()

    def update(self, denoised):
        reports = []
        with torch.enable_grad():
            for _ in range(self.config.updates_per_step):
                before = [p.detach().clone() for p in self.parameters]
                optimizer_before = deepcopy(self.optimizer.state_dict())
                loss, val, _ = self.objective(denoised)
                train_before, val_before = float(loss.detach()), float(val.detach())
                self.optimizer.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters, 1.); self.optimizer.step()
                with torch.no_grad():
                    train_after, val_after, change = self.objective(denoised)
                    accepted = (bool(torch.isfinite(train_after)) and float(train_after) <= train_before + 1e-9
                                and float(val_after) <= val_before - 1e-9
                                and float(change) <= self.config.max_weighted_phase_change)
                    if not accepted:
                        for p, original in zip(self.parameters, before): p.copy_(original)
                        self.optimizer.load_state_dict(optimizer_before)
                    self.accepted += int(accepted); self.attempted += 1
                reports.append(dict(accepted=accepted, train_before=train_before, heldout_before=val_before,
                    candidate_train=float(train_after), candidate_heldout=float(val_after), candidate_phase_change=float(change)))
        return reports
