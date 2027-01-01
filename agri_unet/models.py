"""TempCNN (pixel time series) and a temporal U-Net (shared 2-D encoder per date)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TempCNN(nn.Module):
    """1-D CNN over time, after Pelletier et al. (2019). Input [N, T, C]."""

    def __init__(self, in_channels: int, n_classes: int, hidden: int = 64,
                 kernel: int = 5, dropout: float = 0.3):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv1d(cin, cout, kernel, padding=kernel // 2),
                                 nn.BatchNorm1d(cout), nn.ReLU(inplace=True),
                                 nn.Dropout(dropout))

        self.convs = nn.Sequential(block(in_channels, hidden), block(hidden, hidden),
                                   block(hidden, hidden))
        self.head = nn.Sequential(nn.Linear(2 * hidden, 4 * hidden), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(4 * hidden, n_classes))

    def forward(self, x):
        h = self.convs(x.transpose(1, 2))                 # [N, hidden, T]
        return self.head(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))


def _conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(8, cout), nn.ReLU(inplace=True))


class TemporalUNet(nn.Module):
    """U-Net whose encoder runs on every date with shared weights.

    Encoder features are pooled over time (mean + max over real dates) at each
    scale, then decoded once. Works with any number of dates, so weights
    pre-trained on another region/calendar can be reused.

    Inputs: x [B, T, C, H, W] reflectance, valid [B, T, H, W] bool (clear pixels),
    doy [B, T] day of year, date_mask [B, T] bool (False = padded date).
    """

    EXTRA = 3     # valid flag, sin(doy), cos(doy)

    def __init__(self, in_channels: int, n_classes: int, base_width: int = 32,
                 parents: list[int] | None = None):
        """`parents` turns the head into a fine-class head: one output per fine class,
        `parents[i]` being the group (0..n_classes-1) of fine class i, or -1 for none.
        forward() still returns the n_classes group logits, so coarse labels can
        train a fine head; `fine=True` returns the fine logits."""
        super().__init__()
        self.parents = None
        if parents is not None:
            if set(range(n_classes)) - set(parents):
                raise ValueError("every class group needs at least one fine class")
            self.parents = [int(q) for q in parents]
        n_out = len(parents) if parents is not None else n_classes
        self.n_classes = n_classes
        w = base_width
        widths = [w, 2 * w, 4 * w, 8 * w]
        self.enc = nn.ModuleList()
        cin = in_channels + self.EXTRA
        for cout in widths:
            self.enc.append(_conv_block(cin, cout))
            cin = cout
        self.fuse = nn.ModuleList([nn.Conv2d(2 * c, c, 1) for c in widths])
        self.up = nn.ModuleList([nn.ConvTranspose2d(widths[i], widths[i - 1], 2, stride=2)
                                 for i in range(3, 0, -1)])
        self.dec = nn.ModuleList([_conv_block(2 * widths[i - 1], widths[i - 1])
                                  for i in range(3, 0, -1)])
        self.head = nn.Conv2d(w, n_out, 1)

    def group_logits(self, logits):
        """Fine logits [B, F, H, W] -> group logits [B, K, H, W].

        log-sum-exp over the children: softmax of the result is the summed
        probability of each group among the grouped fine classes.
        """
        if self.parents is None:
            return logits
        par = torch.as_tensor(self.parents, device=logits.device)
        return torch.stack([torch.logsumexp(logits[:, par == g].float(), dim=1)
                            for g in range(self.n_classes)], dim=1)

    def forward(self, x, valid, doy, date_mask=None, fine=False):
        b, t, c, h, w = x.shape
        if date_mask is None:
            date_mask = torch.ones(b, t, dtype=torch.bool, device=x.device)
        ang = 2 * math.pi * doy.float() / 365.0
        ones = torch.ones(b, t, 1, h, w, device=x.device, dtype=x.dtype)
        v = valid.unsqueeze(2).to(x.dtype)
        inp = torch.cat([x * v, v, ones * torch.sin(ang)[:, :, None, None, None],
                         ones * torch.cos(ang)[:, :, None, None, None]], dim=2)
        feat = inp.reshape(b * t, c + self.EXTRA, h, w)

        m = date_mask.to(x.dtype)                               # [B, T]
        denom = m.sum(dim=1).clamp(min=1.0)[:, None, None, None]
        skips = []
        for i, block in enumerate(self.enc):
            if i:
                feat = F.max_pool2d(feat, 2)
            feat = block(feat)
            f = feat.reshape(b, t, *feat.shape[1:])
            mm = m[:, :, None, None, None]
            mean = (f * mm).sum(dim=1) / denom
            mx = f.masked_fill(mm == 0, float("-inf")).amax(dim=1)
            skips.append(self.fuse[i](torch.cat([mean, mx], dim=1)))

        out = skips[-1]
        for up, dec, skip in zip(self.up, self.dec, reversed(skips[:-1])):
            out = dec(torch.cat([up(out), skip], dim=1))
        logits = self.head(out)
        return logits if fine else self.group_logits(logits)


def head_parents(ckpt: dict, classes: list[str]) -> list[int] | None:
    """Group index of each fine class stored in a checkpoint; None for a plain head.

    Also None when a class of `classes` has no fine class under it: the head is
    then re-initialised as a plain one.
    """
    names = ckpt.get("fine_parents")
    if not names:
        return None
    parents = [classes.index(n) if n in classes else -1 for n in names]
    return None if set(range(len(classes))) - set(parents) else parents
