"""Fold frozen LIA's linear blur and stride convolution. Verify against encoder per GPU."""

import torch
import torch.nn.functional as F
from torch import nn
import math


class Layer(nn.Module):
    def __init__(self, layer):
        super().__init__()
        blur = layer[0] if type(layer[0]).__name__ == "Blur" else None
        c = layer[int(blur is not None)]
        w = c.weight.float() * c.scale
        self.pad = c.padding
        self.stride = c.stride
        assert c.bias is None
        if blur is not None:
            assert blur.pad[0] == blur.pad[1] and c.padding == 0
            self.pad = blur.pad[0]
            h = blur.kernel.flip((0, 1))
            w = F.conv_transpose2d(w.flatten(0, 1)[:, None], h[None, None]).reshape(
                *w.shape[:2], w.shape[-1] + len(h) - 1, w.shape[-1] + len(h) - 1
            )
        self.act = type(layer[-1]).__name__ == "FusedLeakyReLU"
        self.bias = layer[-1].bias.flatten().half() if self.act else None
        self.weight = w.half().contiguous(memory_format=torch.channels_last)

    def forward(self, x):
        y = F.conv2d(x, self.weight, self.bias, stride=self.stride, padding=self.pad)
        return F.leaky_relu_(y, 0.2).mul_(math.sqrt(2)) if self.act else y


class FastLIA(nn.Module):
    def __init__(self, model):
        super().__init__()
        layers = model.convs
        self.first = Layer(layers[0])
        self.blocks = nn.ModuleList(
            nn.ModuleList((Layer(l.conv1), Layer(l.conv2), Layer(l.skip)))
            for l in layers[1:-1]
        )
        self.last = (
            (layers[-1].weight * layers[-1].scale)
            .half()
            .contiguous(memory_format=torch.channels_last)
        )

    def forward(self, x):
        x = self.first(x.half())
        for a, b, c in self.blocks:
            x = b(a(x)).add_(c(x)).mul_(1 / math.sqrt(2))
        return F.conv2d(x, self.last).flatten(1).float()
