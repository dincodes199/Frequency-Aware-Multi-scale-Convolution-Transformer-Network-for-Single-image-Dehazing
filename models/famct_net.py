# -*- coding: utf-8 -*-
"""
FAMCT-Net: Frequency-Aware Multi-scale Convolution-Transformer Network for single-image dehazing (ICPR 2026).
Encoder-decoder with hybrid convolution / window-attention blocks and a fixed CDF 9/7 wavelet
low/high-frequency split at three scales. build_net() gives the configuration used in the paper.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from einops import rearrange
from einops.layers.torch import Rearrange
try:
    from timm.layers import trunc_normal_, DropPath
except ImportError:          # older timm
    from timm.models.layers import trunc_normal_, DropPath

from models.layers import BasicConv


# =============================
# Swin-style attention blocks
# =============================

class WMSA(nn.Module):
    """ Windowed Multi-head Self-Attention (like SCUNet), with safe head_dim. """

    def __init__(self, input_dim, output_dim, head_dim, window_size, type):
        super(WMSA, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.window_size = window_size
        self.type = type

        # --------- FIX: make head_dim always valid for this input_dim ----------
        eff_head_dim = head_dim
        if input_dim < eff_head_dim or (input_dim % eff_head_dim) != 0:
            # find largest divisor of input_dim that is <= original head_dim
            candidates = [
                d for d in range(min(eff_head_dim, input_dim), 0, -1)
                if input_dim % d == 0
            ]
            if len(candidates) == 0:
                eff_head_dim = 1
            else:
                eff_head_dim = candidates[0]
            print(f"[WMSA] Adjust head_dim from {head_dim} to {eff_head_dim} for C={input_dim}")

        self.head_dim = eff_head_dim
        self.scale = self.head_dim ** -0.5
        self.n_heads = self.input_dim // self.head_dim
        assert self.n_heads > 0, "n_heads must be >= 1"

        # qkv projection
        self.embedding_layer = nn.Linear(self.input_dim, 3 * self.input_dim, bias=True)

        # learnable relative position bias
        rel_size = (2 * window_size - 1) * (2 * window_size - 1)
        rel_params = torch.zeros(rel_size, self.n_heads)
        trunc_normal_(rel_params, std=.02)
        rel_params = rel_params.view(
            2 * window_size - 1,
            2 * window_size - 1,
            self.n_heads
        ).permute(2, 0, 1)
        self.relative_position_params = nn.Parameter(rel_params)

        self.linear = nn.Linear(self.input_dim, self.output_dim)

    def generate_mask(self, h, w, p, shift):
        # attention mask for shifted windows
        attn_mask = torch.zeros(
            h, w, p, p, p, p,
            dtype=torch.bool,
            device=self.relative_position_params.device
        )
        if self.type == 'W':
            return attn_mask

        s = p - shift
        attn_mask[-1, :, :s, :, s:, :] = True
        attn_mask[-1, :, s:, :, :s, :] = True
        attn_mask[:, -1, :, :s, :, s:] = True
        attn_mask[:, -1, :, s:, :, :s] = True
        attn_mask = rearrange(
            attn_mask,
            'w1 w2 p1 p2 p3 p4 -> 1 1 (w1 w2) (p1 p2) (p3 p4)'
        )
        return attn_mask

    def relative_embedding(self):
        cord = torch.tensor(
            np.array([[i, j] for i in range(self.window_size)
                      for j in range(self.window_size)]),
            device=self.relative_position_params.device
        )
        relation = cord[:, None, :] - cord[None, :, :] + self.window_size - 1
        return self.relative_position_params[
            :,
            relation[:, :, 0].long(),
            relation[:, :, 1].long()
        ]

    def forward(self, x):
        # x: [B, H, W, C]
        if self.type != 'W':
            x = torch.roll(
                x,
                shifts=(-(self.window_size // 2), -(self.window_size // 2)),
                dims=(1, 2)
            )

        x = rearrange(
            x,
            'b (w1 p1) (w2 p2) c -> b w1 w2 p1 p2 c',
            p1=self.window_size, p2=self.window_size
        )
        h_windows = x.size(1)
        w_windows = x.size(2)

        x = rearrange(
            x,
            'b w1 w2 p1 p2 c -> b (w1 w2) (p1 p2) c',
            p1=self.window_size, p2=self.window_size
        )

        qkv = self.embedding_layer(x)
        q, k, v = rearrange(
            qkv,
            'b nw np (threeh c) -> threeh b nw np c',
            c=self.head_dim
        ).chunk(3, dim=0)

        sim = torch.einsum('hbwpc,hbwqc->hbwpq', q, k) * self.scale
        sim = sim + rearrange(self.relative_embedding(), 'h p q -> h 1 1 p q')

        if self.type != 'W':
            attn_mask = self.generate_mask(
                h_windows, w_windows, self.window_size,
                shift=self.window_size // 2
            )
            sim = sim.masked_fill_(attn_mask, float("-inf"))

        probs = nn.functional.softmax(sim, dim=-1)
        output = torch.einsum('hbwij,hbwjc->hbwic', probs, v)
        output = rearrange(output, 'h b w p c -> b w p (h c)')
        output = self.linear(output)
        output = rearrange(
            output,
            'b (w1 w2) (p1 p2) c -> b (w1 p1) (w2 p2) c',
            w1=h_windows, p1=self.window_size
        )

        if self.type != 'W':
            output = torch.roll(
                output,
                shifts=(self.window_size // 2, self.window_size // 2),
                dims=(1, 2)
            )
        return output


class Block(nn.Module):
    """ Swin-like transformer block used inside ConvTransBlock. """

    def __init__(self, input_dim, output_dim, head_dim,
                 window_size, drop_path, type='W', input_resolution=None):
        super(Block, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        assert type in ['W', 'SW']
        self.type = type
        if input_resolution is not None and input_resolution <= window_size:
            self.type = 'W'

        self.ln1 = nn.LayerNorm(input_dim)
        self.msa = WMSA(input_dim, input_dim, head_dim, window_size, self.type)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.ln2 = nn.LayerNorm(input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 4 * input_dim),
            nn.GELU(),
            nn.Linear(4 * input_dim, output_dim),
        )

    def forward(self, x):
        x = x + self.drop_path(self.msa(self.ln1(x)))
        x = x + self.drop_path(self.mlp(self.ln2(x)))
        return x


class ConvTransBlock(nn.Module):
    """ Hybrid conv + swin block. """

    def __init__(self, conv_dim, trans_dim, head_dim,
                 window_size, drop_path, type='W', input_resolution=None):
        super(ConvTransBlock, self).__init__()
        self.conv_dim = conv_dim
        self.trans_dim = trans_dim
        self.head_dim = head_dim
        self.window_size = window_size
        self.drop_path = drop_path
        self.type = type
        self.input_resolution = input_resolution

        if self.input_resolution is not None and self.input_resolution <= self.window_size:
            self.type = 'W'

        self.trans_block = Block(
            self.trans_dim, self.trans_dim,
            self.head_dim, self.window_size,
            self.drop_path, self.type, self.input_resolution
        )
        self.conv1_1 = nn.Conv2d(
            self.conv_dim + self.trans_dim,
            self.conv_dim + self.trans_dim,
            1, 1, 0, bias=True
        )
        self.conv1_2 = nn.Conv2d(
            self.conv_dim + self.trans_dim,
            self.conv_dim + self.trans_dim,
            1, 1, 0, bias=True
        )

        self.conv_block = nn.Sequential(
            nn.Conv2d(self.conv_dim, self.conv_dim, 3, 1, 1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(self.conv_dim, self.conv_dim, 3, 1, 1, bias=False)
        )

    def forward(self, x):
        conv_x, trans_x = torch.split(
            self.conv1_1(x),
            (self.conv_dim, self.trans_dim),
            dim=1
        )
        conv_x = self.conv_block(conv_x) + conv_x

        trans_x = Rearrange('b c h w -> b h w c')(trans_x)
        trans_x = self.trans_block(trans_x)
        trans_x = Rearrange('b h w c -> b c h w')(trans_x)

        res = self.conv1_2(torch.cat((conv_x, trans_x), dim=1))
        x = x + res
        return x


# ==================================
# 9/7 Wavelet-based LF/HF splitting
# ==================================

class WaveletSplit(nn.Module):
    """
    Fixed 9/7 wavelet-style low-pass / high-pass split per channel.

    - low-frequency:  x convolved with 9x9 separable 9/7 kernel (per channel, depthwise)
    - high-frequency: x - low
    """

    def __init__(self, channels, kernel_size=9):
        super(WaveletSplit, self).__init__()
        assert kernel_size == 9, "This implementation uses 9/7 with 9 taps."

        # Standard 9/7 biorthogonal low-pass analysis filter (one common variant)
        h = torch.tensor([
            0.0267487574,
           -0.0168641184,
           -0.0782232665,
            0.2668641184,
            0.6029490182,
            0.2668641184,
           -0.0782232665,
           -0.0168641184,
            0.0267487574
        ], dtype=torch.float32)  # [9]

        # 2D separable kernel: outer product h * h^T
        lp2d = torch.outer(h, h)              # [9, 9]
        lp2d = lp2d / lp2d.sum()              # normalize so it preserves DC

        k = kernel_size
        lp2d = lp2d.view(1, 1, k, k)          # [1,1,9,9]
        lp2d = lp2d.repeat(channels, 1, 1, 1) # [C,1,9,9] for depthwise conv

        self.register_buffer("lp_kernel", lp2d)
        self.channels = channels
        self.pad = k // 2

    def forward(self, x):
        # x: [B, C, H, W]
        # Depthwise low-pass
        lf = F.conv2d(
            x, self.lp_kernel,
            bias=None, stride=1,
            padding=self.pad, groups=self.channels
        )
        hf = x - lf
        return lf, hf


# =============================
# OKNet-style SCM & FAM
# =============================

class SCM(nn.Module):
    """ Shallow feature extraction on downsampled image. """

    def __init__(self, out_plane):
        super(SCM, self).__init__()
        self.main = nn.Sequential(
            BasicConv(3, out_plane // 4, kernel_size=3, stride=1, relu=True),
            BasicConv(out_plane // 4, out_plane // 2, kernel_size=1, stride=1, relu=True),
            BasicConv(out_plane // 2, out_plane // 2, kernel_size=3, stride=1, relu=True),
            BasicConv(out_plane // 2, out_plane, kernel_size=1, stride=1, relu=False),
            nn.InstanceNorm2d(out_plane, affine=True)
        )

    def forward(self, x):
        return self.main(x)


class FAM(nn.Module):
    """ Feature Aggregation Module: concatenation + 3x3 conv. """

    def __init__(self, channel):
        super(FAM, self).__init__()
        self.merge = BasicConv(channel * 2, channel, kernel_size=3, stride=1, relu=False)

    def forward(self, x1, x2):
        return self.merge(torch.cat([x1, x2], dim=1))


# =============================
# SCUNet-style encoder/decoder
# =============================

class EBlockSCU(nn.Module):
    """ Encoder block: stack of ConvTransBlocks with same channels. """

    def __init__(self, channels, num_blocks=2, head_dim=16,
                 window_size=8, input_resolution=256, drop_path_rate=0.0):
        super(EBlockSCU, self).__init__()
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_blocks)]
        blocks = []
        for i in range(num_blocks):
            t_type = 'W' if i % 2 == 0 else 'SW'
            blocks.append(
                ConvTransBlock(
                    conv_dim=channels // 2,
                    trans_dim=channels // 2,
                    head_dim=head_dim,
                    window_size=window_size,
                    drop_path=dpr[i],
                    type=t_type,
                    input_resolution=input_resolution
                )
            )
        self.body = nn.Sequential(*blocks)

    def forward(self, x):
        return self.body(x)


class DBlockSCU(nn.Module):
    """ Decoder block: same structure as encoder, but used in upsampling path. """

    def __init__(self, channels, num_blocks=2, head_dim=16,
                 window_size=8, input_resolution=256, drop_path_rate=0.0):
        super(DBlockSCU, self).__init__()
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_blocks)]
        blocks = []
        for i in range(num_blocks):
            t_type = 'W' if i % 2 == 0 else 'SW'
            blocks.append(
                ConvTransBlock(
                    conv_dim=channels // 2,
                    trans_dim=channels // 2,
                    head_dim=head_dim,
                    window_size=window_size,
                    drop_path=dpr[i],
                    type=t_type,
                    input_resolution=input_resolution
                )
            )
        self.body = nn.Sequential(*blocks)

    def forward(self, x):
        return self.body(x)


# =====================================
# Hybrid network: OKNet macro + SCUNet
# with 9/7 LF/HF splitting
# =====================================

class OKNet_SCUNetHybrid(nn.Module):
    def __init__(self, base_channel=32, num_blocks=2,
                 head_dim=16, window_size=8,
                 input_resolution=256, drop_path_rate=0.0):
        super(OKNet_SCUNetHybrid, self).__init__()

        self.base = base_channel
        self.head_dim = head_dim
        self.window_size = window_size

        # Encoder blocks
        self.Encoder = nn.ModuleList([
            EBlockSCU(base_channel,
                      num_blocks=num_blocks,
                      head_dim=head_dim,
                      window_size=window_size,
                      input_resolution=input_resolution,
                      drop_path_rate=drop_path_rate),          # level x
            EBlockSCU(base_channel * 2,
                      num_blocks=num_blocks,
                      head_dim=head_dim,
                      window_size=window_size,
                      input_resolution=input_resolution // 2,
                      drop_path_rate=drop_path_rate),          # level x/2
            EBlockSCU(base_channel * 4,
                      num_blocks=num_blocks,
                      head_dim=head_dim,
                      window_size=window_size,
                      input_resolution=input_resolution // 4,
                      drop_path_rate=drop_path_rate),          # level x/4
        ])

        # Wavelet splits at x, x/2, x/4
        self.split1 = WaveletSplit(base_channel)       # after Encoder[0]
        self.split2 = WaveletSplit(base_channel * 2)   # after Encoder[1]
        self.split3 = WaveletSplit(base_channel * 4)   # after Encoder[2]

        # Feature extraction convs (macro OKNet-style)
        self.feat_extract = nn.ModuleList([
            BasicConv(3, base_channel, kernel_size=3, relu=True, stride=1),                   # 0: 3 -> base (x)
            BasicConv(base_channel, base_channel * 2, kernel_size=3, relu=True, stride=2),    # 1: base -> 2*base (x?x/2)
            BasicConv(base_channel * 2, base_channel * 4, kernel_size=3, relu=True, stride=2),# 2: 2*base -> 4*base (x/2?x/4)
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=4, relu=True,
                      stride=2, transpose=True),                                             # 3: 4*base -> 2*base (x/4?x/2)
            BasicConv(base_channel * 2, base_channel, kernel_size=4, relu=True,
                      stride=2, transpose=True),                                             # 4: 2*base -> base (x/2?x)
            BasicConv(base_channel, 3, kernel_size=3, relu=False, stride=1)                  # 5: base -> 3  (output)
        ])

        # Decoder blocks
        self.Decoder = nn.ModuleList([
            DBlockSCU(base_channel * 4,
                      num_blocks=num_blocks,
                      head_dim=head_dim,
                      window_size=window_size,
                      input_resolution=input_resolution // 4,
                      drop_path_rate=drop_path_rate),          # at x/4
            DBlockSCU(base_channel * 2,
                      num_blocks=num_blocks,
                      head_dim=head_dim,
                      window_size=window_size,
                      input_resolution=input_resolution // 2,
                      drop_path_rate=drop_path_rate),          # at x/2
            DBlockSCU(base_channel,
                      num_blocks=num_blocks,
                      head_dim=head_dim,
                      window_size=window_size,
                      input_resolution=input_resolution,
                      drop_path_rate=drop_path_rate),          # at x
        ])

        # 1x1 convs after concatenation of HF skip + upsample
        self.Convs = nn.ModuleList([
            BasicConv(base_channel * 4, base_channel * 2, kernel_size=1, relu=True, stride=1),  # 0: 4*base -> 2*base (x/2)
            BasicConv(base_channel * 2, base_channel, kernel_size=1, relu=True, stride=1),      # 1: 2*base -> base   (x)
        ])

        # output heads at x/4 and x/2
        self.ConvsOut = nn.ModuleList([
            BasicConv(base_channel * 4, 3, kernel_size=3, relu=False, stride=1),  # from 4*base (x/4)
            BasicConv(base_channel * 2, 3, kernel_size=3, relu=False, stride=1),  # from 2*base (x/2)
        ])

        # FAM & SCM like OKNet
        self.FAM1 = FAM(base_channel * 4)   # for x/4 level
        self.SCM1 = SCM(base_channel * 4)   # for x_4
        self.FAM2 = FAM(base_channel * 2)   # for x/2 level
        self.SCM2 = SCM(base_channel * 2)   # for x_2

    def forward(self, x):
        """
        Returns a list [out_x4, out_x2, out_x] like OKNet.
        """
        B, C, H, W = x.shape

        # image pyramid
        x_2 = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
        x_4 = F.interpolate(x_2, scale_factor=0.5, mode="bilinear", align_corners=False)

        # shallow context on x/2 and x/4
        z2 = self.SCM2(x_2)  # [B, 2*base, H/2, W/2]
        z4 = self.SCM1(x_4)  # [B, 4*base, H/4, W/4]

        outputs = []

        # --------- level x (full) ----------
        x0 = self.feat_extract[0](x)             # [B, base,   H,   W]
        res1 = self.Encoder[0](x0)               # [B, base,   H,   W]
        lf1, hf1 = self.split1(res1)             # both [B, base, H, W]

        # --------- level x/2 ----------
        z = self.feat_extract[1](lf1)            # [B, 2*base, H/2, W/2]
        z = self.FAM2(z, z2)                     # fuse with SCM2(x_2)
        res2 = self.Encoder[1](z)                # [B, 2*base, H/2, W/2]
        lf2, hf2 = self.split2(res2)             # both [B, 2*base, H/2, W/2]

        # --------- level x/4 ----------
        z = self.feat_extract[2](lf2)            # [B, 4*base, H/4, W/4]
        z = self.FAM1(z, z4)                     # fuse with SCM1(x_4)
        res3 = self.Encoder[2](z)                # [B, 4*base, H/4, W/4]
        lf3, hf3 = self.split3(res3)             # both [B, 4*base, H/4, W/4]

        # --------- decoder from x/4 ----------
        z = self.Decoder[0](lf3)                 # [B, 4*base, H/4, W/4]
        z = z + hf3                              # fuse HF3 into decoder stream
        z_out4 = self.ConvsOut[0](z)             # [B, 3, H/4, W/4]
        z = self.feat_extract[3](z)              # [B, 2*base, H/2, W/2]
        outputs.append(z_out4 + x_4)

        # --------- x/2 stage with HF2 skip ----------
        z = torch.cat([z, hf2], dim=1)           # [B, 4*base, H/2, W/2]
        z = self.Convs[0](z)                     # [B, 2*base, H/2, W/2]
        z = self.Decoder[1](z)                   # [B, 2*base, H/2, W/2]
        z_out2 = self.ConvsOut[1](z)             # [B, 3, H/2, W/2]
        z = self.feat_extract[4](z)              # [B, base, H, W]
        outputs.append(z_out2 + x_2)

        # --------- x stage with HF1 skip ----------
        z = torch.cat([z, hf1], dim=1)           # [B, 2*base, H, W]
        z = self.Convs[1](z)                     # [B, base, H, W]
        z = self.Decoder[2](z)                   # [B, base, H, W]
        z = self.feat_extract[5](z)              # [B, 3, H, W]
        outputs.append(z + x)

        return outputs


# public name used in the paper
FAMCTNet = OKNet_SCUNetHybrid


# =============================
# Builder / sanity check
# =============================

def build_net(base_channel=32, num_blocks=4,
              head_dim=16, window_size=8,
              input_resolution=256, drop_path_rate=0.0):
    return OKNet_SCUNetHybrid(
        base_channel=base_channel,
        num_blocks=num_blocks,
        head_dim=head_dim,
        window_size=window_size,
        input_resolution=input_resolution,
        drop_path_rate=drop_path_rate
    )


if __name__ == "__main__":
    model = build_net()
    x = torch.randn(2, 3, 256, 256)
    outs = model(x)
    for i, o in enumerate(outs):
        print(f"out[{i}] shape:", o.shape)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Trainable params:", num_params)
