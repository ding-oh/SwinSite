"""The SwinSite network: a U-shaped encoder-decoder of Conv Block3D and Swin Block3D stages.

Input and output are channel-first voxel grids: x [B, 18, X, Y, Z] -> p [B, 1, X, Y, Z], the per-voxel probability
of belonging to a ligand binding site. Each spatial size must be a multiple of window_size * 16, the window size
times the total downscaling of the four encoder stages. Attribute names are the keys of the released checkpoints
and stay fixed.
"""

import numpy as np
import torch
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import einsum
from torch import nn


def _triple(value, name):
    """Return a per-axis (x, y, z) array for an int or a length-3 sequence."""
    if isinstance(value, int):
        return np.array([value, value, value])
    if len(value) != 3:
        raise ValueError(f"{name} {value!r}: an int or a sequence of three ints")
    return np.array(value)


class CyclicShift3D(nn.Module):
    """Roll a channel-last volume [B, X, Y, Z, C] by a displacement along the three spatial axes."""

    def __init__(self, displacement):
        super().__init__()
        self.displacement = _triple(displacement, "displacement")

    def forward(self, x):
        return torch.roll(x, shifts=(self.displacement[0], self.displacement[1], self.displacement[2]), dims=(1, 2, 3))


class Residual3D(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class PreNorm3D(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class FeedForward3D(nn.Module):
    """The MLP of a Swin block: Linear, GELU, Linear."""

    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.drop(self.net(x))


def create_mask3D(window_size, displacement, x_shift, y_shift, z_shift):
    """Attention mask [n, n] (n = voxels per window) for the windows on the far edge of one shifted axis.

    After the cyclic shift those windows hold voxels from opposite sides of the volume; pairs that were not adjacent
    before the shift get -inf, so shifted-window attention never mixes them.
    """
    window_size = _triple(window_size, "window_size")
    displacement = _triple(displacement, "displacement")
    for axis in range(3):
        if not 0 < displacement[axis] < window_size[axis]:
            raise ValueError(f"displacement {displacement[axis]} on axis {axis}: must lie in (0, {window_size[axis]})")

    mask = torch.zeros(window_size[0] * window_size[1] * window_size[2],
                       window_size[0] * window_size[1] * window_size[2])
    mask = rearrange(mask, '(x1 y1 z1) (x2 y2 z2) -> x1 y1 z1 x2 y2 z2',
                     x1=window_size[0], y1=window_size[1], x2=window_size[0], y2=window_size[1])

    x_dist, y_dist, z_dist = displacement[0], displacement[1], displacement[2]

    if x_shift:
        mask[-x_dist:, :, :, :-x_dist, :, :] = float('-inf')
        mask[:-x_dist, :, :, -x_dist:, :, :] = float('-inf')

    if y_shift:
        mask[:, -y_dist:, :, :, :-y_dist, :] = float('-inf')
        mask[:, :-y_dist, :, :, -y_dist:, :] = float('-inf')

    if z_shift:
        mask[:, :, -z_dist:, :, :, :-z_dist] = float('-inf')
        mask[:, :, :-z_dist, :, :, -z_dist:] = float('-inf')

    return rearrange(mask, 'x1 y1 z1 x2 y2 z2 -> (x1 y1 z1) (x2 y2 z2)')


def get_relative_distances(window_size):
    """Pairwise voxel offsets inside one window, [n, n, 3]."""
    window_size = _triple(window_size, "window_size")
    indices = torch.tensor(
        np.array(
            [[x, y, z] for x in range(window_size[0]) for y in range(window_size[1]) for z in range(window_size[2])]))
    return indices[None, :, :] - indices[:, None, :]


class WindowAttention3D(nn.Module):
    """Multi-head self-attention inside non-overlapping 3D windows (W-MSA), or shifted windows (SW-MSA).

    A learned bias indexed by the relative offset of two voxels in a window is added to the attention logits.
    """

    def __init__(self, dim, heads, head_dim, shifted, window_size):
        super().__init__()
        window_size = _triple(window_size, "window_size")

        inner_dim = head_dim * heads
        self.heads = heads
        self.scale = head_dim ** -0.5
        self.window_size = window_size
        self.shifted = shifted

        if self.shifted:
            displacement = window_size // 2
            self.cyclic_shift = CyclicShift3D(-displacement)
            self.cyclic_back_shift = CyclicShift3D(displacement)
            self.x_mask = nn.Parameter(create_mask3D(window_size=window_size, displacement=displacement,
                                                     x_shift=True, y_shift=False, z_shift=False), requires_grad=False)
            self.y_mask = nn.Parameter(create_mask3D(window_size=window_size, displacement=displacement,
                                                     x_shift=False, y_shift=True, z_shift=False), requires_grad=False)
            self.z_mask = nn.Parameter(create_mask3D(window_size=window_size, displacement=displacement,
                                                     x_shift=False, y_shift=False, z_shift=True), requires_grad=False)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        relative_indices = get_relative_distances(window_size)
        for i in range(len(window_size)):
            relative_indices[:, :, i] += window_size[i] - 1
        self.register_buffer("relative_indices", relative_indices)
        self.pos_embedding = nn.Parameter(
            torch.randn(2 * window_size[0] - 1, 2 * window_size[1] - 1, 2 * window_size[2] - 1)
        )

        self.softmax = nn.Softmax(dim=-1)
        self.to_out = nn.Linear(inner_dim, dim)

    def forward(self, x):
        if self.shifted:
            x = self.cyclic_shift(x)

        _, n_x, n_y, n_z, _, h = *x.shape, self.heads

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        nw_x = n_x // self.window_size[0]
        nw_y = n_y // self.window_size[1]
        nw_z = n_z // self.window_size[2]

        q, k, v = map(
            lambda t: rearrange(t, 'b (nw_x w_x) (nw_y w_y) (nw_z w_z) (h d) -> b h (nw_x nw_y nw_z) (w_x w_y w_z) d',
                                h=h, w_x=self.window_size[0], w_y=self.window_size[1], w_z=self.window_size[2]), qkv)

        dots = einsum('b h w i d, b h w j d -> b h w i j', q, k) * self.scale

        dots += self.pos_embedding[self.relative_indices[:, :, 0].long(),
                                   self.relative_indices[:, :, 1].long(),
                                   self.relative_indices[:, :, 2].long()]

        if self.shifted:
            dots = rearrange(dots, 'b h (n_x n_y n_z) i j -> b h n_y n_z n_x i j', n_x=nw_x, n_y=nw_y)
            dots[:, :, :, :, -1] += self.x_mask

            dots = rearrange(dots, 'b h n_y n_z n_x i j -> b h n_x n_z n_y i j')
            dots[:, :, :, :, -1] += self.y_mask

            dots = rearrange(dots, 'b h n_x n_z n_y i j -> b h n_x n_y n_z i j')
            dots[:, :, :, :, -1] += self.z_mask

            dots = rearrange(dots, 'b h n_y n_z n_x i j -> b h (n_x n_y n_z) i j')

        attn = self.softmax(dots)
        out = einsum('b h w i j, b h w j d -> b h w i d', attn, v)

        out = rearrange(out, 'b h (nw_x nw_y nw_z) (w_x w_y w_z) d -> b (nw_x w_x) (nw_y w_y) (nw_z w_z) (h d)',
                        h=h, w_x=self.window_size[0], w_y=self.window_size[1], w_z=self.window_size[2],
                        nw_x=nw_x, nw_y=nw_y, nw_z=nw_z)
        out = self.to_out(out)

        if self.shifted:
            out = self.cyclic_back_shift(out)
        return out


class SwinBlock3D(nn.Module):
    """One Swin Transformer layer on a channel-last volume: pre-norm window attention, then a pre-norm MLP."""

    def __init__(self, dim, heads, head_dim, mlp_dim, shifted, window_size, dropout=0.0):
        super().__init__()
        self.attention_block = Residual3D(PreNorm3D(dim, WindowAttention3D(
            dim=dim,
            heads=heads,
            head_dim=head_dim,
            shifted=shifted,
            window_size=window_size,
        )))
        self.mlp_block = Residual3D(PreNorm3D(dim, FeedForward3D(
            dim=dim,
            hidden_dim=mlp_dim,
            dropout=dropout
        )))

    def forward(self, x):
        x = self.attention_block(x)
        return self.mlp_block(x)


class Norm(nn.Module):
    """LayerNorm over the channel axis of a channel-first volume [B, C, X, Y, Z]."""

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            Rearrange('b c h w d -> b h w d c'),
            nn.LayerNorm(dim),
            Rearrange('b h w d c -> b c h w d')
        )

    def forward(self, x):
        return self.net(x)


class PatchMerging3D(nn.Module):
    """Spatial downsampling: a strided Conv3d followed by LayerNorm."""

    def __init__(self, in_dim, out_dim, downscaling_factor):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_dim, out_dim, kernel_size=downscaling_factor, stride=downscaling_factor),
            Norm(dim=out_dim),
        )

    def forward(self, x):
        return self.net(x)


class PatchExpanding3D(nn.Module):
    """Spatial upsampling: a strided ConvTranspose3d followed by LayerNorm."""

    def __init__(self, in_dim, out_dim, up_scaling_factor):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose3d(in_dim, out_dim, kernel_size=up_scaling_factor, stride=up_scaling_factor),
            Norm(out_dim),
        )

    def forward(self, x):
        return self.net(x)


class FinalExpand3D(nn.Module):
    """The last upsampling to the input resolution: ConvTranspose3d, LayerNorm and PReLU."""

    def __init__(self, in_dim, out_dim, up_scaling_factor):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose3d(in_dim, out_dim, kernel_size=up_scaling_factor, stride=up_scaling_factor),
            Norm(out_dim),
            nn.PReLU()
        )

    def forward(self, x):
        return self.net(x)


class ConvBlock(nn.Module):
    """Conv Block3D: two grouped 3x3x3 convolutions, each with LayerNorm and PReLU, gated by the block input."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        groups = min(in_ch, out_ch)
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, groups=groups),
            Norm(dim=out_ch),
            nn.PReLU(),

            nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, groups=groups),
            Norm(dim=out_ch),
            nn.PReLU(),
        )

    def forward(self, x):
        return self.net(x) * x.clone()


def _swin_layers(dim, layers, heads, head_dim, window_size, dropout):
    """Pairs of regular and shifted-window Swin blocks, layers // 2 pairs."""
    if layers % 2:
        raise ValueError(f"layers {layers}: must be even, one regular and one shifted block per pair")
    return nn.ModuleList([
        nn.ModuleList([
            SwinBlock3D(dim=dim, heads=heads, head_dim=head_dim, mlp_dim=dim * 4,
                        shifted=False, window_size=window_size, dropout=dropout),
            SwinBlock3D(dim=dim, heads=heads, head_dim=head_dim, mlp_dim=dim * 4,
                        shifted=True, window_size=window_size, dropout=dropout),
        ])
        for _ in range(layers // 2)
    ])


class Encoder(nn.Module):
    """One encoder stage: Patch Merging3D, then a Conv Block3D branch and a Swin Block3D branch, summed."""

    def __init__(self, in_dims, hidden_dimension, layers, downscaling_factor, num_heads, head_dim,
                 window_size, dropout=0.0):
        super().__init__()
        self.patch_partition = PatchMerging3D(in_dim=in_dims, out_dim=hidden_dimension,
                                              downscaling_factor=downscaling_factor)
        self.conv_block = ConvBlock(in_ch=hidden_dimension, out_ch=hidden_dimension)
        self.re1 = Rearrange('b c h w d -> b h w d c')
        self.swin_layers = _swin_layers(hidden_dimension, layers, num_heads, head_dim, window_size, dropout)
        self.re2 = Rearrange('b h w d c -> b c h w d')

    def forward(self, x):
        x = self.patch_partition(x)
        x2 = self.conv_block(x)

        x = self.re1(x)
        for regular_block, shifted_block in self.swin_layers:
            x = regular_block(x)
            x = shifted_block(x)
        x = self.re2(x)

        return x + x2


class Decoder(nn.Module):
    """One decoder stage: Patch Expanding3D, then a Conv Block3D branch and a Swin Block3D branch, summed."""

    def __init__(self, in_dims, out_dims, layers, up_scaling_factor, num_heads, head_dim,
                 window_size, dropout=0.0):
        super().__init__()
        self.patch_expand = PatchExpanding3D(in_dim=in_dims, out_dim=out_dims,
                                             up_scaling_factor=up_scaling_factor)
        self.conv_block = ConvBlock(in_ch=out_dims, out_ch=out_dims)
        self.re1 = Rearrange('b c h w d -> b h w d c')
        self.swin_layers = _swin_layers(out_dims, layers, num_heads, head_dim, window_size, dropout)
        self.re2 = Rearrange('b h w d c -> b c h w d')

    def forward(self, x):
        x = self.patch_expand(x)
        x2 = self.conv_block(x)

        x = self.re1(x)
        for regular_block, shifted_block in self.swin_layers:
            x = regular_block(x)
            x = shifted_block(x)
        x = self.re2(x)

        return x + x2


class Converge(nn.Module):
    """Skip connection: add the encoder features of the same level, then LayerNorm."""

    def __init__(self, dim):
        super().__init__()
        self.norm = Norm(dim=dim)

    def forward(self, x, enc_x):
        if x.shape != enc_x.shape:
            raise ValueError(f"decoder {tuple(x.shape)} and encoder {tuple(enc_x.shape)} features differ in shape")
        return self.norm(x + enc_x)


class SwinUnet3D(nn.Module):
    """Four encoder stages, three decoder stages with skip connections, a final upsampling and a sigmoid head."""

    def __init__(self, *, hidden_dim, layers, heads, in_channel=1, num_classes=2, head_dim=32,
                 window_size=7, downscaling_factors=(2, 2, 2, 2), dropout=0.0, stl_channels=32):
        super().__init__()

        self.dsf = downscaling_factors
        self.window_size = window_size

        self.enc12 = Encoder(in_dims=in_channel, hidden_dimension=hidden_dim, layers=layers[0],
                             downscaling_factor=downscaling_factors[0], num_heads=heads[0],
                             head_dim=head_dim, window_size=window_size, dropout=dropout)
        self.enc3 = Encoder(in_dims=hidden_dim, hidden_dimension=hidden_dim * 2, layers=layers[1],
                            downscaling_factor=downscaling_factors[1], num_heads=heads[1],
                            head_dim=head_dim, window_size=window_size, dropout=dropout)
        self.enc4 = Encoder(in_dims=hidden_dim * 2, hidden_dimension=hidden_dim * 4, layers=layers[2],
                            downscaling_factor=downscaling_factors[2], num_heads=heads[2],
                            head_dim=head_dim, window_size=window_size, dropout=dropout)
        self.enc5 = Encoder(in_dims=hidden_dim * 4, hidden_dimension=hidden_dim * 8, layers=layers[3],
                            downscaling_factor=downscaling_factors[3], num_heads=heads[3],
                            head_dim=head_dim, window_size=window_size, dropout=dropout)

        self.dec4 = Decoder(in_dims=hidden_dim * 8, out_dims=hidden_dim * 4, layers=layers[2],
                            up_scaling_factor=downscaling_factors[3], num_heads=heads[2],
                            head_dim=head_dim, window_size=window_size, dropout=dropout)
        self.dec3 = Decoder(in_dims=hidden_dim * 4, out_dims=hidden_dim * 2, layers=layers[1],
                            up_scaling_factor=downscaling_factors[2], num_heads=heads[1],
                            head_dim=head_dim, window_size=window_size, dropout=dropout)
        self.dec12 = Decoder(in_dims=hidden_dim * 2, out_dims=hidden_dim, layers=layers[0],
                             up_scaling_factor=downscaling_factors[1], num_heads=heads[0],
                             head_dim=head_dim, window_size=window_size, dropout=dropout)

        self.converge4 = Converge(hidden_dim * 4)
        self.converge3 = Converge(hidden_dim * 2)
        self.converge12 = Converge(hidden_dim)

        self.final = FinalExpand3D(in_dim=hidden_dim, out_dim=stl_channels,
                                   up_scaling_factor=downscaling_factors[0])
        self.out = nn.Sequential(
            nn.Conv3d(stl_channels, num_classes, kernel_size=1)
        )
        self.finalact = nn.Sigmoid()

        self.init_weight()

    def forward(self, img):
        x_ws, y_ws, z_ws = _triple(self.window_size, "window_size")
        _, _, x_s, y_s, z_s = img.shape
        for axis, size, ws in (("x", x_s, x_ws), ("y", y_s, y_ws), ("z", z_s, z_ws)):
            if size % (ws * 16):
                raise ValueError(f"{axis}-axis size {size}: must be a multiple of window_size * 16 = {ws * 16}")

        down12_1 = self.enc12(img)
        down3 = self.enc3(down12_1)
        down4 = self.enc4(down3)
        features = self.enc5(down4)

        up4 = self.dec4(features)
        up4 = self.converge4(up4, down4)

        up3 = self.dec3(up4)
        up3 = self.converge3(up3, down3)

        up12 = self.dec12(up3)
        up12 = self.converge12(up12, down12_1)

        out = self.final(up12)
        out = self.out(out)
        return self.finalact(out)

    def init_weight(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            if isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)


def SwinSite(in_channel=18, hidden_dim=96, layers=(2, 2, 2, 2), heads=(3, 6, 9, 12), num_classes=1,
             window_size=3, **kwargs):
    """The released SwinSite configuration: 18 input channels, hidden dimension 96, 3/6/9/12 heads, window 3."""
    return SwinUnet3D(in_channel=in_channel, hidden_dim=hidden_dim, layers=layers, heads=heads,
                      num_classes=num_classes, window_size=window_size, **kwargs)
