"""Two-pass diffusion objective with within-device dispersive regularization."""
import argparse
import math
from typing import NamedTuple

import torch


class Losses(NamedTuple):
    total: torch.Tensor
    diffusion: torch.Tensor
    dispersive: torch.Tensor


class DiffusionInputs(NamedTuple):
    noisy_denoising: torch.Tensor
    denoising_step: torch.Tensor
    denoising_noise: torch.Tensor
    noisy_dispersion: torch.Tensor
    dispersive_step: torch.Tensor
    dispersive_noise: torch.Tensor


def _float_work(x):
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def category_dispersive_loss(features, labels, *, tau=0.1, eps=1e-8):
    """Differentiable same-category loss; zero if no valid class is present."""
    if not math.isfinite(tau) or not math.isfinite(eps) or tau <= 0 or eps <= 0:
        raise ValueError("tau and eps must be finite and positive")
    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("labels must contain one class per sample")
    terms = []
    layers = []
    valid_groups = []
    for c in torch.unique(labels):
        ids = torch.where(labels == c)[0]
        if len(ids) >= 2:
            ij = torch.triu_indices(len(ids), len(ids), offset=1, device=labels.device)
            valid_groups.append((ids[ij[0]], ids[ij[1]]))
    for name in ("e1", "e2", "e3"):
        feat = features[name]
        if feat.ndim < 2 or feat.shape[0] != len(labels) or feat.device != labels.device:
            raise ValueError(f"{name} must be batched and on labels.device")
        f = _float_work(feat.reshape(len(labels), -1))
        f_norm = f / torch.linalg.vector_norm(f, dim=1, keepdim=True).clamp_min(eps)
        layers.append(f_norm)
        for i, j in valid_groups:
            log_weights = -(f_norm[i] - f_norm[j]).square().sum(dim=1) / tau
            terms.append(torch.logsumexp(log_weights, dim=0) - math.log(len(i)))
    if not terms:
        return sum(f.sum() * 0 for f in layers)
    return torch.stack(terms).mean()


def matched_diffusion_inputs(z0, labels, alpha_bar, *, generator=None):
    """Generate both branches. alpha_bar[k-1] stores the coefficient for step k."""
    if z0.ndim < 2 or not z0.is_floating_point() or len(z0) == 0:
        raise ValueError("z0 must be a nonempty batched floating-point tensor")
    if labels.shape != (len(z0),) or labels.device != z0.device or labels.dtype != torch.long:
        raise ValueError("labels must be torch.long, shape (batch,), on z0.device")
    alpha = torch.as_tensor(alpha_bar, dtype=_float_work(z0).dtype, device=z0.device)
    if alpha.ndim != 1 or not len(alpha) or not torch.isfinite(alpha).all() or ((alpha < 0) | (alpha > 1)).any():
        raise ValueError("alpha_bar is a nonempty vector of cumulative coefficients in [0,1]")
    t_max = len(alpha)
    _, inverse = torch.unique(labels, sorted=True, return_inverse=True)
    n, c = len(z0), int(inverse.max()) + 1
    step = torch.randint(1, t_max+1, (n,), device=z0.device, generator=generator)
    noise = torch.randn(z0.shape, dtype=z0.dtype, device=z0.device, generator=generator)
    class_step = torch.randint(1, t_max+1, (c,), device=z0.device, generator=generator)
    class_noise = torch.randn((c, *z0.shape[1:]), dtype=z0.dtype, device=z0.device, generator=generator)
    shared_step, shared_noise = class_step[inverse], class_noise[inverse]
    def diffuse(t, e):
        a = alpha[t-1].reshape((n,) + (1,)*(z0.ndim-1))
        return (torch.sqrt(a)*z0 + torch.sqrt(1-a)*e).to(z0.dtype)
    return DiffusionInputs(diffuse(step, noise), step, noise,
                           diffuse(shared_step, shared_noise), shared_step, shared_noise)


def cdldm_objective(noise_predictor, z0, labels, alpha_bar, *,
                    tau=0.1, lambda_disp=0.1, eps=1e-8, generator=None):
    """Apply the two passes using the same network; does not update parameters."""
    if not math.isfinite(lambda_disp) or lambda_disp < 0:
        raise ValueError("lambda_disp must be finite and nonnegative")
    b = matched_diffusion_inputs(z0, labels, alpha_bar, generator=generator)
    normalized_time = b.denoising_step.to(_float_work(z0).dtype) / len(alpha_bar)
    predicted = noise_predictor(b.noisy_denoising, normalized_time, labels)
    if predicted.shape != z0.shape:
        raise ValueError("predicted noise must have the same shape as z0")
    residual = _float_work(predicted) - _float_work(b.denoising_noise)
    diff = residual.reshape(len(z0), -1).square().sum(dim=1).mean()
    features = noise_predictor.encode_precondition(b.noisy_dispersion)
    disp = category_dispersive_loss(features, labels, tau=tau, eps=eps)
    return Losses(diff + lambda_disp*disp, diff, disp)


@torch.no_grad()
def self_test():
    tau = 0.1
    labels = torch.tensor([0, 0, 1, 1, 2], dtype=torch.long)
    z0 = torch.tensor([[1., 0.], [-1., 0.], [1., 0.], [0., 2.], [0., 0.]])
    features = {name: z0 for name in ("e1", "e2", "e3")}
    torch.testing.assert_close(category_dispersive_loss(features, labels, tau=tau),
                               torch.tensor(-3/tau))
    torch.testing.assert_close(category_dispersive_loss({k: v*50 for k,v in features.items()}, labels, tau=tau),
                               torch.tensor(-3/tau))
    torch.testing.assert_close(category_dispersive_loss(features, torch.arange(5)), torch.tensor(0.))
    alphas = torch.tensor([.9, .8, .7, .6])
    b = matched_diffusion_inputs(z0, labels, alphas, generator=torch.Generator().manual_seed(72))
    for i, j in ((0, 1), (2, 3)):
        torch.testing.assert_close(b.dispersive_step[i], b.dispersive_step[j])
        torch.testing.assert_close(b.dispersive_noise[i], b.dispersive_noise[j])
        torch.testing.assert_close(b.noisy_dispersion[i]-b.noisy_dispersion[j],
                                   alphas[b.dispersive_step[i]-1].sqrt() * (z0[i]-z0[j]))
        assert not torch.equal(b.denoising_noise[i], b.denoising_noise[j])
    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []
        def forward(self, x, t, y):
            self.calls.append("denoising")
            assert torch.all((t > 0) & (t <= 1))
            return torch.zeros_like(x)
        def encode_precondition(self, x):
            self.calls.append("precondition")
            return {k: x for k in ("e1", "e2", "e3")}
    model = Stub().eval()
    losses = cdldm_objective(model, z0, labels, alphas, tau=tau,
                             generator=torch.Generator().manual_seed(72))
    assert model.calls == ["denoising", "precondition"]
    torch.testing.assert_close(losses.diffusion, b.denoising_noise.square().sum(dim=1).mean())
    torch.testing.assert_close(losses.total, losses.diffusion + 0.1*losses.dispersive)
    assert -4/tau <= losses.dispersive <= 0
    print("Two-pass dispersive objective passed synthetic forward-only checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        parser.print_help()

