"""Final DiffPIR sampler with measured complex carriers."""
from dataclasses import asdict
import torch
from .refinement import ForwardPhaseRefiner, IterativePhaseConfig
from .phase_networks import CoilPhaseNet
from .prior import sigma_schedule
from .operators import SpenMagnitudeOperator


class CarrierPhaseRefiner(ForwardPhaseRefiner):
    def __init__(self, encoding, magnitudes, raw, correction_state, carrier, config=None):
        if carrier.shape != magnitudes.shape or not torch.is_complex(carrier):
            raise ValueError('Measured carrier must be complex and match coil magnitudes')
        if not bool(torch.isfinite(carrier).all()):
            raise ValueError('Nonfinite carrier')
        with torch.random.fork_rng(devices=[raw.device.index] if raw.is_cuda else []):
            torch.random.default_generator.manual_seed(0)
            if raw.is_cuda: torch.cuda.manual_seed(0)
            residual = CoilPhaseNet().to(raw.device)
            # Start from an exact identity residual, including inactive channels.
            with torch.no_grad():
                residual.net[-1].weight.zero_(); residual.net[-1].bias.zero_()
        self.carrier = carrier.detach().clone()
        self.correction_offset = correction_state.get('phase_offset', torch.zeros(
            raw.shape[-2]//2,raw.shape[-1],device=raw.device)).to(raw.device)
        super().__init__(encoding, magnitudes, raw, correction_state,
                         dict(state_dict=residual.state_dict()), config or IterativePhaseConfig())

    def phase(self):
        correction, residual = super().phase()
        return correction + self.correction_offset, residual

    def operator(self):
        with torch.no_grad():
            correction, residual = self.phase()
            fields = self.magnitudes * self.carrier * torch.exp(1j * residual[None])
            corrected = self.y.clone()
            corrected[:, :, 1::2] *= torch.exp(-1j * correction)[None, None]
        return SpenMagnitudeOperator(self.a, fields), corrected

    def objective(self, denoised):
        correction, residual = self.phase()
        magnitude = (denoised.detach().clamp(-1, 1) + 1) / 2
        image = self.magnitudes * self.carrier * torch.exp(1j * residual[None]) * magnitude
        prediction = torch.einsum('ij,bcjw->bciw', self.a, image)
        full_phase = torch.stack([torch.zeros_like(correction), correction], 1).reshape(*self.shape)
        prediction = prediction * torch.exp(1j * full_phase)[None, None]
        error = (prediction - self.y).abs().square()
        train = error[..., self.train_ro].mean() / self.scale
        # A spatial guard against localized degradation. The denoiser has seen
        # all measurements, so this is NOT independent held-out validation.
        guard = error[..., ~self.train_ro].mean() / self.scale
        correction_energy = self.y[:, :, 1::2].abs().square().sum((0, 1))
        field_energy = self.magnitudes.square() * magnitude.square()
        dc = torch.angle(torch.exp(1j * (correction - self.initial_correction)))
        df = torch.angle(torch.exp(1j * (residual - self.initial_fields)))
        change = ((correction_energy * dc.square()).sum() / correction_energy.sum().clamp_min(1e-12)
                  + (field_energy * df[None].square()).sum() / field_energy.sum().clamp_min(1e-12))
        penalty = self.config.trust_weight * change
        return train + penalty, guard + penalty, change.sqrt()


@torch.no_grad()
def reconstruct_with_carrier(prior, encoding, magnitudes, raw, initial, correction_state,
                             carrier, config=None, steps=60, sigma_noise=.02, lamb=1., seed=73):
    cfg = config or IterativePhaseConfig()
    fitter = CarrierPhaseRefiner(encoding, magnitudes, raw, correction_state, carrier, cfg)
    op, corrected = fitter.operator()
    x, trace = initial.clone(), []
    schedule = sigma_schedule(steps, 80., .02, raw.device)
    maximum_normal = 0.
    for i, (sigma, following) in enumerate(zip(schedule[:-1], schedule[1:])):
        denoised = prior(x, sigma)
        report = []
        if float(sigma) <= cfg.update_sigma_max and i % cfg.update_every == 0:
            before = fitter.accepted
            report = fitter.update(denoised)
            if fitter.accepted > before:
                op, corrected = fitter.operator()
        rho = 2 * lamb * sigma_noise**2 / sigma.square()
        solved = op.proximal(denoised, corrected, rho)
        normal = op.adjoint(op.forward(solved) - corrected) + rho * (solved - denoised)
        rhs = op.adjoint(corrected - op.forward(torch.zeros_like(denoised))) + rho * denoised
        maximum_normal = max(maximum_normal, float(normal.norm() / rhs.norm().clamp_min(1e-12)))
        x = solved + (following / sigma) * (x - solved)
        assert bool(torch.isfinite(x).all())
        if report or i % 10 == 0 or i == steps - 1:
            trace.append(dict(step=i, sigma=float(sigma), phase_attempted=fitter.attempted,
                phase_accepted=fitter.accepted, measurement_nrmse=float(op.relative_residual(solved, corrected)),
                phase_updates=report))
    correction, residual = [v.detach() for v in fitter.phase()]
    state = dict(correction={k:v.detach().cpu() for k,v in fitter.correction.state_dict().items()},
                 residual={k:v.detach().cpu() for k,v in fitter.fields.state_dict().items()},
                 carrier=fitter.carrier.cpu())
    return x, correction, residual, state, dict(config=asdict(cfg), learned_phase_parameters=1933,
        phase_updates_attempted=fitter.attempted, phase_updates_accepted=fitter.accepted,
        maximum_normal_relative_residual=maximum_normal,
        measurement_nrmse=float(op.relative_residual(x, corrected)),trace=trace,
        magnitude_prior_frozen=True,ground_truth_phase_used=False,
        guard_is_independent_validation=False,
        refinement_guard='Train and every-fifth-RO-column consistency must both improve; '
                         'the magnitude estimate uses all measurements, so the guard is not independent validation.')
