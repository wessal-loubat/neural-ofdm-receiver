"""Neural models for the OFDM receiver.

NeuralChannelEstimator: a CNN that refines the LS channel estimate.
(The full neural receiver will be added next, reusing ResidualBlock.)

Run `python -m src.models` for a quick shape / identity check.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Pre-activation residual block: [LayerNorm -> ReLU -> Conv3x3] x 2 + skip.

    Input/output: [batch, channels, num_ofdm_symbols, num_subcarriers].
    The 3x3 kernels mix neighbouring resource elements in time and frequency,
    which is where the channel correlation lives.
    """

    def __init__(self, num_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(num_channels, num_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(num_channels, num_channels, 3, padding=1)

    def forward(self, x):
        # Parameter-free layer norm over (channels, time, frequency)
        z = self.conv1(F.relu(F.layer_norm(x, x.shape[1:])))
        z = self.conv2(F.relu(F.layer_norm(z, z.shape[1:])))
        return x + z


class NeuralChannelEstimator(nn.Module):
    """CNN that refines the LS channel estimate (residual learning).

        h_hat = h_ls + CNN([Re(h_ls), Im(h_ls), log10(N0)])

    Inputs
        h_ls: [B, 1, A, 1, 1, T, F] complex, output of sionna LSChannelEstimator
        no:   [B] noise variance
    Output
        h_hat: same shape as h_ls
    The last conv is zero-initialized, so the untrained network returns exactly
    the LS estimate: training can only start from LS and improve on it.
    """

    def __init__(self, num_rx_ant=2, num_channels=64, num_blocks=4):
        super().__init__()
        self.conv_in = nn.Conv2d(2 * num_rx_ant + 1, num_channels, 3, padding=1)
        self.blocks = nn.Sequential(*[ResidualBlock(num_channels)
                                      for _ in range(num_blocks)])
        self.conv_out = nn.Conv2d(num_channels, 2 * num_rx_ant, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, h_ls, no):
        h = h_ls[:, 0, :, 0, 0]                                  # [B, A, T, F]
        b, a, t, f = h.shape
        log_no = torch.log10(no.expand(b)).reshape(b, 1, 1, 1).expand(b, 1, t, f)
        x = torch.cat([h.real, h.imag, log_no.to(h.real.dtype)], dim=1)
        z = self.conv_out(self.blocks(self.conv_in(x)))          # [B, 2A, T, F]
        h_hat = h + torch.complex(z[:, :a], z[:, a:])
        return h_hat[:, None, :, None, None]                     # [B, 1, A, 1, 1, T, F]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = NeuralChannelEstimator()
    h_ls = torch.randn(8, 1, 2, 1, 1, 14, 76, dtype=torch.complex64)
    no = torch.full([8], 0.1)
    h_hat = model(h_ls, no)
    assert h_hat.shape == h_ls.shape, h_hat.shape
    assert torch.allclose(h_hat, h_ls), "untrained model should return LS"
    print(f"OK: output shape {tuple(h_hat.shape)}, "
          f"{count_parameters(model):,} trainable parameters")
