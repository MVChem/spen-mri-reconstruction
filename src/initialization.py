"""Measurement-based neural odd/even phase initialization."""
from dataclasses import asdict, dataclass
import torch
from .phase_networks import smooth_pe, RobustTinyPhaseNet


@dataclass
class AcquiredPhaseInitConfig:
    steps: int = 1200
    learning_rate: float = .01
    evidence_sigma: float = .8
    smooth_weight: float = .002
    energy_weight: float = .0001
    seed: int = 0


def fit_acquired_neural_phase(raw,odd,even,config=None):
    cfg=config or AcquiredPhaseInitConfig()
    if raw.ndim!=4 or raw.shape[0]!=1 or raw.shape[1] not in [1,4]:
        raise ValueError('Expected one complex acquisition with one or four receivers')
    if not torch.is_complex(raw) or raw.shape[-2]%2:
        raise ValueError('Expected complex data with an even PE size')
    h,w=raw.shape[-2]//2,raw.shape[-1]
    with torch.no_grad():
        normalized=raw.detach()/raw.abs().square().mean().sqrt().clamp_min(1e-12)
        o=smooth_pe(torch.einsum('ij,cjw->ciw',odd,normalized[0,:,::2]),cfg.evidence_sigma)
        e=smooth_pe(torch.einsum('ij,cjw->ciw',even,normalized[0,:,1::2]),cfg.evidence_sigma)
        if raw.shape[1]==4:
            ot,et,ov,ev=o[:3],e[:3],o[3:],e[3:]
            train_columns=torch.ones(w,dtype=torch.bool,device=raw.device)
            val_columns=train_columns
        else:
            ot,et,ov,ev=o,e,o,e
            train_columns=torch.arange(w,device=raw.device)%5!=0
            val_columns=~train_columns
        def evidence(left,right,columns):
            mo,me=left.abs().square().sum(0).sqrt(),right.abs().square().sum(0).sqrt()
            cross=(right*left.conj()).sum(0)
            noise=(me[:,columns]-mo[:,columns]).std()
            mask=(mo>2*noise)&(me>2*noise)&columns[None]
            if not bool(mask.any()):raise ValueError('No phase-fitting foreground')
            mask &= cross.abs()>=torch.quantile(cross.abs()[mask],.2)
            weights=mask.float()*torch.minimum(mo,me)
            return cross/cross.abs().clamp_min(1e-12),weights/weights.max().clamp_min(1e-12)
        unit,weights=evidence(ot,et,train_columns)
        validation_unit,validation_weights=evidence(ov,ev,val_columns)
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=raw.device),
            torch.linspace(-1,1,w,device=raw.device),indexing='ij')
        coords=torch.stack([xx,yy],-1).reshape(-1,2)
        gx=torch.angle((unit[:,1:]*unit[:,:-1].conj()*weights[:,1:]*weights[:,:-1]).sum())*(w-1)/2
        gy=torch.angle((unit[1:]*unit[:-1].conj()*weights[1:]*weights[:-1]).sum())*(h-1)/2
        linear=gx*xx+gy*yy
        constant=torch.angle((weights*unit*torch.exp(-1j*linear)).sum())
        offsets=[torch.zeros_like(linear),(linear+constant).detach()]
    devices=[raw.device.index] if raw.is_cuda else []
    candidates=[];winner=None
    for start,offset in enumerate(offsets):
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(cfg.seed)
            if raw.is_cuda:torch.cuda.manual_seed(cfg.seed)
            net=RobustTinyPhaseNet().to(raw.device)
        optimizer=torch.optim.AdamW(net.parameters(),lr=cfg.learning_rate,weight_decay=.0001)
        def objective():
            phase=offset+net(coords,(h,w),(h,w))
            q=torch.exp(1j*phase)
            smooth=(torch.angle(q[1:]*q[:-1].conj()).square().mean()
                    +torch.angle(q[:,1:]*q[:,:-1].conj()).square().mean())
            penalty=cfg.smooth_weight*smooth+cfg.energy_weight*(1-q.real).mean()
            train=(weights*(1-(q*unit.conj()).real)).sum()/weights.sum()+penalty
            val=(validation_weights*(1-(q*validation_unit.conj()).real)).sum()/validation_weights.sum()+penalty
            return train,val
        with torch.no_grad():initial_train,initial_val=objective()
        best_value=float(initial_val);best_step=0
        best={k:v.detach().clone() for k,v in net.state_dict().items()}
        for step in range(cfg.steps):
            train,_=objective();optimizer.zero_grad(set_to_none=True);train.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
            with torch.no_grad():
                _,val=objective()
                if float(val)<best_value:
                    best_value,best_step=float(val),step+1
                    best={k:v.detach().clone() for k,v in net.state_dict().items()}
        net.load_state_dict(best)
        with torch.no_grad():
            phase=(offset+net(coords,(h,w),(h,w))).detach()
            train,val=objective()
        candidate=dict(start='zero' if start==0 else 'measurement_linear_carrier',
            initial_train=float(initial_train),initial_validation=float(initial_val),
            final_train=float(train),final_validation=float(val),best_step=best_step)
        candidates.append(candidate)
        if winner is None or best_value<winner[0]:
            state=dict(state_dict={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
                phase_offset=offset.cpu().clone(),coarse_shape=[h,w],config=asdict(cfg))
            winner=(best_value,phase,state,start)
    _,phase,state,selected=winner
    return phase,state,dict(config=asdict(cfg),parameter_count=1801,
        selected_start=candidates[selected]['start'],candidates=candidates,
        phase_rms_rad=float(phase.square().mean().sqrt()),
        holdout='Fourth physical receiver' if raw.shape[1]==4 else 'Every fifth raw RO column',
        fitting_domain='Decoded odd/even InvA evidence; applied to original even acquired rows',
        smoothing='PE only, confined within independent RO columns',
        polynomial_fit_used=False,ground_truth_phase_used=False,reference_image_used=False)
