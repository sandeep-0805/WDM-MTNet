"""Novel architectural modules for WDM-MTNet: Haar DWT/IDWT, HFDR, and ASGCB."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from encoder import ConvBNAct


class DepthwiseSeparableConv(nn.Module):
    """TensorRT-friendly depthwise-separable residual block."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.dw = ConvBNAct(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
        )
        self.pw = ConvBNAct(channels, channels, kernel_size=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


def _build_haar_filters(channels: int) -> torch.Tensor:
    """Create orthonormal 2x2 Haar filter bank of shape (4 * channels, 1, 2, 2)."""
    ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
    lh = torch.tensor([[0.5, -0.5], [0.5, -0.5]], dtype=torch.float32)
    hl = torch.tensor([[0.5, 0.5], [-0.5, -0.5]], dtype=torch.float32)
    hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
    bank = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)  # (4, 1, 2, 2)
    return bank.repeat(channels, 1, 1, 1)


class HaarDWT2d(nn.Module):
    """
    Parameter-free, orthonormal 2D Haar Discrete Wavelet Transform.

    Implemented purely via grouped strided 2x2 conv2d for full ONNX/TensorRT compatibility.
    Unlike 2D DCT/FFT, Haar sub-bands preserve exact spatial locality.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.register_buffer("filters", _build_haar_filters(channels), persistent=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, h, w = x.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        y = F.conv2d(x, self.filters, stride=2, groups=self.channels)
        ll = y[:, 0::4, :, :]
        lh = y[:, 1::4, :, :]
        hl = y[:, 2::4, :, :]
        hh = y[:, 3::4, :, :]
        return ll, lh, hl, hh


class HaarIDWT2d(nn.Module):
    """Exact orthonormal inverse 2D Haar Wavelet Transform via grouped transposed conv."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.register_buffer("filters", _build_haar_filters(channels), persistent=False)

    def forward(
        self,
        ll: torch.Tensor,
        lh: torch.Tensor,
        hl: torch.Tensor,
        hh: torch.Tensor,
        target_hw: Tuple[int, int],
    ) -> torch.Tensor:
        b, c, h, w = ll.shape
        # Interleave [LL, LH, HL, HH] per channel to match grouped filter layout
        stacked = torch.stack([ll, lh, hl, hh], dim=2).reshape(b, 4 * c, h, w)
        out = F.conv_transpose2d(stacked, self.filters, stride=2, groups=self.channels)
        target_h, target_w = target_hw
        return out[:, :, :target_h, :target_w]


class HFDR(nn.Module):
    """
    Haar Frequency-Spatial Decoupled Refinement (HFDR).

    Decouples skip/encoder maps into low-frequency structural semantics (LL)
    and directional high-frequency edge/vascular cues (LH, HL, HH), refines each
    domain with specialized lightweight convolutions, suppresses high-frequency
    glare via spatial-channel frequency gating, and reconstructs via Haar IDWT.
    """

    def __init__(self, channels: int, layerscale_init: float = 0.1) -> None:
        super().__init__()
        self.dwt = HaarDWT2d(channels)
        self.idwt = HaarIDWT2d(channels)

        # Low-frequency multi-scale structural context
        self.lf_d1 = ConvBNAct(channels, channels, kernel_size=3, padding=1, dilation=1, groups=channels)
        self.lf_d2 = ConvBNAct(channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels)
        self.lf_fuse = ConvBNAct(channels, channels, kernel_size=1, padding=0)

        # High-frequency directional edge/micro-vessel branches
        self.dir_lh = ConvBNAct(channels, channels, kernel_size=(1, 3), padding=(0, 1), groups=channels)
        self.dir_hl = ConvBNAct(channels, channels, kernel_size=(3, 1), padding=(1, 0), groups=channels)
        self.dir_hh = ConvBNAct(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.hf_mix = ConvBNAct(3 * channels, 3 * channels, kernel_size=1, padding=0)

        # Glare-suppressing frequency attention gate
        self.hf_gate = nn.Sequential(
            nn.Conv2d(3 * channels, 3 * channels, kernel_size=3, padding=1, groups=3 * channels, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(3 * channels, 3 * channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), layerscale_init))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, h, w = x.shape
        ll, lh, hl, hh = self.dwt(x)

        # Low-frequency branch
        ll_ref = ll + self.lf_fuse(self.lf_d1(ll) + self.lf_d2(ll))

        # High-frequency directional branch
        hf_in = torch.cat([lh, hl, hh], dim=1)
        h_dir = torch.cat([self.dir_lh(lh), self.dir_hl(hl), self.dir_hh(hh)], dim=1)
        gate = self.hf_gate(hf_in)
        hf_ref = hf_in + gate * self.hf_mix(h_dir)

        c = x.shape[1]
        lh_ref, hl_ref, hh_ref = hf_ref[:, :c], hf_ref[:, c : 2 * c], hf_ref[:, 2 * c :]
        reconstructed = self.idwt(ll_ref, lh_ref, hl_ref, hh_ref, target_hw=(h, w))
        out = x + self.gamma * reconstructed
        return out, hf_ref


class ASGCB(nn.Module):
    """
    Axial-Separable Global Context Bottleneck (ASGCB).

    Captures long-range horizontal/vertical lumen context and large-receptive-field
    local structure in linear O(H*W*(H+W)) complexity using 100% TensorRT-native ops.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.row_conv = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(inplace=True),
        )
        self.col_conv = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm1d(channels),
            nn.SiLU(inplace=True),
        )
        self.local_lk = ConvBNAct(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.proj = ConvBNAct(channels, channels, kernel_size=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Row-wise & column-wise global strip descriptors
        row_ctx = self.row_conv(x.mean(dim=3))  # (B, C, H)
        col_ctx = self.col_conv(x.mean(dim=2))  # (B, C, W)
        axial_attn = torch.sigmoid(row_ctx.unsqueeze(3) * col_ctx.unsqueeze(2))

        local_ctx = self.local_lk(x)
        fused = self.proj(local_ctx + x * axial_attn)
        return x + fused
