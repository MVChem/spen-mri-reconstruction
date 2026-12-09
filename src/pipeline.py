"""Final manuscript reconstruction with measurement-estimated phase."""
import numpy as np
import torch
from .initialization import AcquiredPhaseInitConfig, fit_acquired_neural_phase
from .phase_networks import pad_inactive_receivers, correct_even_rows
from .sampler import CarrierPhaseRefiner, reconstruct_with_carrier
from .refinement import IterativePhaseConfig
from .scanner_phase import even_odd_phase_fit


@torch.no_grad()
def inva_carrier(y,encoding,inva):
    z=torch.einsum('ij,bcjw->bciw',inva,y)
    prediction=torch.einsum('ij,bcjw->bciw',encoding,z)
    gain=(prediction.conj()*y).sum()/prediction.abs().square().sum().clamp_min(1e-12)
    z=z*gain
    return z/z.abs().clamp_min(1e-12),z,gain


@torch.no_grad()
def common_scanner_phase(corrected,inva):
    z=torch.einsum('ij,bcjw->bciw',inva,corrected)
    phases=[]
    for coil in z[0]:
        image=coil.cpu().numpy();magnitude=np.abs(image)
        fit=even_odd_phase_fit(magnitude,image,magnitude,magnitude,
            coeffs_fit=[1,1,1,1,1,1],morph_open=True,return_smooth_phase=True)
        phases.append(fit.smooth_phase)
    return torch.as_tensor(np.stack(phases),device=corrected.device,dtype=torch.float32)


def calibrate_hybrid_phase(measured,encoding,inva,odd,even,magnitudes,
                           common_phase_enabled=False,initialization=None,refinement=None):
    if torch.is_complex(magnitudes):raise ValueError('Only real coil magnitude fields are allowed')
    correction,state,report=fit_acquired_neural_phase(measured,odd,even,
        initialization or AcquiredPhaseInitConfig())
    if common_phase_enabled:
        common=common_scanner_phase(correct_even_rows(measured,correction),inva)
    else:
        common=torch.zeros_like(measured[0].real)
    calibrated=measured*torch.exp(-1j*common)[None]
    calibrated,amplitudes=pad_inactive_receivers(calibrated,magnitudes)
    corrected=correct_even_rows(calibrated,correction)
    carrier,z,gain=inva_carrier(corrected,encoding,inva)
    config=refinement or IterativePhaseConfig(learning_rate=.0003)
    fitter=CarrierPhaseRefiner(encoding,amplitudes,calibrated,state,carrier,config)
    op,corrected=fitter.operator()
    return dict(observation=calibrated,magnitudes=amplitudes,correction=correction,
        correction_state=state,common_phase=common,carrier=carrier,operator=op,corrected=corrected,
        report=dict(neural_initialization=report,common_phase_enabled=common_phase_enabled,
            common_phase_method='Original scanner per-receiver traditional fit and residual smoothing' if common_phase_enabled else 'Not prescribed for this acquisition protocol',
            carrier='Full complex phase of gain-calibrated InvA images from measured corrected data',
            gain_real=float(gain.real),gain_imag=float(gain.imag),physical_receivers=measured.shape[1],
            learned_parameters=1933,ground_truth_phase_used=False,reference_image_used=False))


def reconstruct_hybrid_phase(prior,encoding,calibration,initial,refinement=None,**sampler):
    return reconstruct_with_carrier(prior,encoding,calibration['magnitudes'],
        calibration['observation'],initial,calibration['correction_state'],calibration['carrier'],
        refinement or IterativePhaseConfig(learning_rate=.0003),**sampler)
