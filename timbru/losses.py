import torch
import torch.nn as nn

class MultiScaleMelLoss(nn.Module):
    """AudioTools/DAC mel loss using the explicit DAC base.yml settings."""
    def __init__(self):
        super().__init__()
        from audiotools import AudioSignal
        from dac.nn.loss import MelSpectrogramLoss
        self.AudioSignal = AudioSignal
        self.loss = MelSpectrogramLoss(
            window_lengths=[32, 64, 128, 256, 512, 1024, 2048],
            n_mels=[5, 10, 20, 40, 80, 160, 320],
            mel_fmin=[0, 0, 0, 0, 0, 0, 0],
            mel_fmax=[None, None, None, None, None, None, None],
            pow=1.0,
            clamp_eps=1e-5,
            mag_weight=0.0,
            log_weight=1.0,
            weight=1.0,
        )

    def forward(self, estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if estimate.ndim != 3 or reference.ndim != 3:
            raise ValueError("Mel loss expects [B,C,T] tensors")
        if estimate.shape != reference.shape:
            raise ValueError(f"Audio shapes must match: {estimate.shape} != {reference.shape}")
        batch, channels, samples = estimate.shape
        # Treat stereo channels as independent examples, then average them.
        x = estimate.reshape(batch * channels, 1, samples).float()
        y = reference.reshape(batch * channels, 1, samples).float()
        x_signal = self.AudioSignal(x, sample_rate=44100)
        y_signal = self.AudioSignal(y, sample_rate=44100)
        # DAC conf/base.yml gives MelSpectrogramLoss.weight=15. The library's
        # forward returns the unweighted distance, so apply that configured
        # factor here exactly once.
        return self.loss(x_signal, y_signal) * 15.0

def weighted_total(message: torch.Tensor, perceptual: torch.Tensor, message_weight: float, perceptual_weight: float) -> torch.Tensor:
    return message_weight * message + perceptual_weight * perceptual
