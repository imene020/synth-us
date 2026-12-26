"""A small U-Net, sized to train on two CPU cores in a sensible time.

Deliberately modest: base 16 channels, three downsamplings. The experiment is
about what the network is trained *on*, not about the architecture, so the
same network is used for every arm and every ablation. Anything bigger would
have made the seven training runs impossible here, and would have changed
nothing about what is being compared.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        b = base
        self.e1, self.e2, self.e3 = _block(1, b), _block(b, 2 * b), _block(2 * b, 4 * b)
        self.bott = _block(4 * b, 8 * b)
        self.u3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, stride=2)
        self.d3 = _block(8 * b, 4 * b)
        self.u2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, stride=2)
        self.d2 = _block(4 * b, 2 * b)
        self.u1 = nn.ConvTranspose2d(2 * b, b, 2, stride=2)
        self.d1 = _block(2 * b, b)
        self.out = nn.Conv2d(b, 1, 1)

    def features(self, x):
        """Bottleneck features, used for the distribution-matching loss."""
        p = F.max_pool2d
        e1 = self.e1(x); e2 = self.e2(p(e1, 2)); e3 = self.e3(p(e2, 2))
        return self.bott(p(e3, 2)), (e1, e2, e3)

    def forward(self, x):
        bt, (e1, e2, e3) = self.features(x)
        d = self.d3(torch.cat([self.u3(bt), e3], 1))
        d = self.d2(torch.cat([self.u2(d), e2], 1))
        d = self.d1(torch.cat([self.u1(d), e1], 1))
        return self.out(d)


def dice_bce(logits, target, eps=1.0):
    """Dice + BCE. Dice carries the small foreground, BCE keeps gradients alive."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(1, 2, 3)) + eps
    den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    return bce + (1 - num / den).mean()


@torch.no_grad()
def dice_score(logits, target, thr=0.5):
    p = (torch.sigmoid(logits) > thr).float()
    num = 2 * (p * target).sum(dim=(1, 2, 3))
    den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    # an empty prediction on an empty mask is a perfect score, not a zero
    return torch.where(den > 0, num / den, torch.ones_like(den))
