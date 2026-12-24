"""Deterministic IQ autoencoder and class-conditional latent denoiser."""
import argparse

import torch
from torch import nn


def _ae_conv(cin, cout):
    return [nn.Conv1d(cin, cout, kernel_size=3, stride=2, padding=1),
            nn.ReLU(), nn.Dropout1d(0.2)]


def _ae_up(cin, cout, *, final=False):
    layer = nn.ConvTranspose1d(cin, cout, kernel_size=3, stride=2,
                               padding=1, output_padding=1)
    return [layer] if final else [layer, nn.ReLU(), nn.Dropout1d(0.2)]


class SignalAE(nn.Module):
    """Symmetric reconstruction AE; deterministic latent, no VAE or KL term."""

    signal_length = 1024

    def __init__(self, latent_dim=64):
        super().__init__()
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive")
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(*_ae_conv(2, 32), *_ae_conv(32, 64),
                                     *_ae_conv(64, 128), *_ae_conv(128, 256))
        self.to_latent = nn.Sequential(nn.Linear(256*64, 512), nn.ReLU(),
                                       nn.Dropout(0.2), nn.Linear(512, latent_dim))
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 256*64), nn.ReLU(), nn.Dropout(0.2))
        self.decoder = nn.Sequential(*_ae_up(256, 128), *_ae_up(128, 64),
                                     *_ae_up(64, 32), *_ae_up(32, 2, final=True))

    def encode(self, x):
        if x.ndim != 3 or x.shape[1:] != (2, self.signal_length):
            raise ValueError("SignalAE input must have shape [B, 2, 1024]")
        return self.to_latent(self.encoder(x).flatten(1))

    def decode(self, z):
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError("SignalAE latent must have shape [B, latent_dim]")
        return self.decoder(self.from_latent(z).reshape(len(z), 256, 64))

    def forward(self, x):
        return self.decode(self.encode(x))


def _si_dropout(cin, cout):
    return [nn.Linear(cin, cout), nn.SiLU(), nn.Dropout(0.2)]


class OracleDenoiser(nn.Module):
    """One label-conditional epsilon network shared across both loss passes."""

    def __init__(self, latent_dim=64, classes=6):
        super().__init__()
        if latent_dim < 1 or classes < 1:
            raise ValueError("latent_dim and classes must be positive")
        self.latent_dim = latent_dim
        self.classes = classes
        self.encoder1 = nn.Sequential(*_si_dropout(latent_dim, 256), nn.Linear(256, 512))
        self.encoder2 = nn.Sequential(*_si_dropout(512, 512), nn.Linear(512, 512))
        self.encoder3 = nn.Sequential(*_si_dropout(512, 512), nn.Linear(512, 512))
        self.bottleneck = nn.Sequential(*_si_dropout(512, 512), *_si_dropout(512, 512))
        self.time_embed = nn.Sequential(nn.Linear(1, 128), nn.SiLU(), nn.Linear(128, 128))
        self.class_embed = nn.Sequential(nn.Embedding(classes, 128), nn.Linear(128, 128), nn.SiLU())
        self.fusion = nn.Sequential(nn.Linear(256, 512), nn.SiLU())
        self.decoder1 = nn.Sequential(*_si_dropout(1024, 512))
        self.decoder2 = nn.Sequential(*_si_dropout(1024, 512))
        self.decoder3 = nn.Sequential(*_si_dropout(1024, 512))
        self.output = nn.Sequential(*_si_dropout(512, 256), nn.Linear(256, latent_dim))

    def encode_precondition(self, z):
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError("OracleDenoiser latent must have shape [B, latent_dim]")
        e1 = self.encoder1(z)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        return {"e1": e1, "e2": e2, "e3": e3}

    def forward(self, z, normalized_t, labels):
        f = self.encode_precondition(z)
        if normalized_t.shape not in ((len(z),), (len(z), 1)):
            raise ValueError("normalized_t must have shape [B] or [B, 1]")
        if labels.shape != (len(z),) or labels.dtype != torch.long:
            raise ValueError("labels must be torch.long of shape [B]")
        t = self.time_embed(normalized_t.reshape(len(z), 1).to(z))
        y = self.class_embed(labels)
        condition = self.fusion(torch.cat((t, y), dim=1))
        b = self.bottleneck(f["e3"]) + condition
        d1 = self.decoder1(torch.cat((b, f["e3"]), dim=1))
        d2 = self.decoder2(torch.cat((d1, f["e2"]), dim=1))
        d3 = self.decoder3(torch.cat((d2, f["e1"]), dim=1))
        return self.output(d3)


@torch.no_grad()
def self_test():
    from dispersive_loss import cdldm_objective

    torch.manual_seed(32)
    ae, denoiser = SignalAE().eval(), OracleDenoiser().eval()
    x = torch.randn(3, 2, 1024)
    z = ae.encode(x)
    assert z.shape == (3, 64)
    torch.testing.assert_close(ae(x), ae.decode(z))
    assert ae.decode(z).shape == x.shape
    t = torch.linspace(0.2, 0.8, 3)
    y = torch.tensor([0, 0, 1])
    features = denoiser.encode_precondition(z)
    assert [v.shape for v in features.values()] == [(3, 512)] * 3
    output = denoiser(z, t, y)
    assert output.shape == z.shape and torch.isfinite(output).all()
    assert not torch.allclose(output, denoiser(z, t, y + 1))
    alpha_bar = torch.cumprod(1-torch.linspace(1e-4, .02, 100), dim=0)
    losses = cdldm_objective(denoiser, z, y, alpha_bar, generator=torch.Generator().manual_seed(3))
    assert all(torch.isfinite(x) for x in losses)
    assert -40 <= losses.dispersive <= 0
    print("AE, conditional noise predictor, and combined two-pass objective passed synthetic forward checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        parser.print_help()

