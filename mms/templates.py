"""Built-in model templates, built programmatically on a Graph with sane
grid positions so they look tidy on the canvas.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

from .graph import Graph

GX = 270   # horizontal grid step
GY = 190   # vertical grid step


class _B:
    """Tiny builder helper: tracks last node, places nodes on a grid."""

    def __init__(self, g: Graph):
        self.g = g

    def n(self, key: str, col: float, row: float, **params):
        return self.g.add_node(key, col * GX, row * GY, params=params or None)

    def chain(self, *nodes):
        for a, b in zip(nodes, nodes[1:]):
            self.g.connect(a.id, b.id, 0)
        return nodes[-1]


# --------------------------------------------------------------------------- #
def unet2d() -> Graph:
    g = Graph()
    b = _B(g)
    base = 32
    inp = b.n("Input", 0, 2, shape="1, 256, 256")
    e1 = b.n("DoubleConv2d", 1, 2, out_channels=base)
    e2 = b.n("Down2d", 2, 3, out_channels=base * 2)
    e3 = b.n("Down2d", 3, 4, out_channels=base * 4)
    e4 = b.n("Down2d", 4, 5, out_channels=base * 8)
    bott = b.n("Down2d", 5, 6, out_channels=base * 16)
    b.chain(inp, e1, e2, e3, e4, bott)
    u4 = b.n("Up2d", 6, 5, out_channels=base * 8)
    u3 = b.n("Up2d", 7, 4, out_channels=base * 4)
    u2 = b.n("Up2d", 8, 3, out_channels=base * 2)
    u1 = b.n("Up2d", 9, 2, out_channels=base)
    for up, deep, skip in ((u4, bott, e4), (u3, u4, e3),
                           (u2, u3, e2), (u1, u2, e1)):
        g.connect(deep.id, up.id, 0)
        g.connect(skip.id, up.id, 1)
    head = b.n("SegmentationHead2d", 10, 2, num_classes=2)
    out = b.n("Output", 11, 2)
    b.chain(u1, head, out)
    return g


def unet3d_small() -> Graph:
    g = Graph()
    b = _B(g)
    base = 16
    inp = b.n("Input", 0, 1.5, shape="1, 64, 64, 64")
    e1 = b.n("DoubleConv3d", 1, 1.5, out_channels=base)
    e2 = b.n("Down3d", 2, 2.5, out_channels=base * 2)
    bott = b.n("Down3d", 3, 3.5, out_channels=base * 4)
    b.chain(inp, e1, e2, bott)
    u2 = b.n("Up3d", 4, 2.5, out_channels=base * 2)
    u1 = b.n("Up3d", 5, 1.5, out_channels=base)
    g.connect(bott.id, u2.id, 0)
    g.connect(e2.id, u2.id, 1)
    g.connect(u2.id, u1.id, 0)
    g.connect(e1.id, u1.id, 1)
    head = b.n("SegmentationHead3d", 6, 1.5, num_classes=2)
    out = b.n("Output", 7, 1.5)
    b.chain(u1, head, out)
    return g


def attention_unet2d() -> Graph:
    g = Graph()
    b = _B(g)
    base = 32
    inp = b.n("Input", 0, 2, shape="1, 256, 256")
    e1 = b.n("DoubleConv2d", 1, 2, out_channels=base)
    e2 = b.n("Down2d", 2, 3, out_channels=base * 2)
    e3 = b.n("Down2d", 3, 4, out_channels=base * 4)
    bott = b.n("Down2d", 4, 5, out_channels=base * 8)
    b.chain(inp, e1, e2, e3, bott)

    a3 = b.n("AttentionGate2d", 5, 4.4)
    u3 = b.n("Up2d", 6, 4, out_channels=base * 4)
    a2 = b.n("AttentionGate2d", 7, 3.4)
    u2 = b.n("Up2d", 8, 3, out_channels=base * 2)
    a1 = b.n("AttentionGate2d", 9, 2.4)
    u1 = b.n("Up2d", 10, 2, out_channels=base)

    # gates: input0 = gating signal (deep), input1 = skip
    g.connect(bott.id, a3.id, 0)
    g.connect(e3.id, a3.id, 1)
    g.connect(bott.id, u3.id, 0)
    g.connect(a3.id, u3.id, 1)

    g.connect(u3.id, a2.id, 0)
    g.connect(e2.id, a2.id, 1)
    g.connect(u3.id, u2.id, 0)
    g.connect(a2.id, u2.id, 1)

    g.connect(u2.id, a1.id, 0)
    g.connect(e1.id, a1.id, 1)
    g.connect(u2.id, u1.id, 0)
    g.connect(a1.id, u1.id, 1)

    head = b.n("SegmentationHead2d", 11, 2, num_classes=2)
    out = b.n("Output", 12, 2)
    b.chain(u1, head, out)
    return g


def resnet_classifier() -> Graph:
    g = Graph()
    b = _B(g)
    inp = b.n("Input", 0, 1, shape="3, 224, 224")
    stem = b.n("Conv2d", 1, 1, out_channels=64, kernel_size="7",
               stride="2", padding="3")
    bn = b.n("BatchNorm2d", 2, 1)
    act = b.n("ReLU", 3, 1)
    pool = b.n("MaxPool2d", 4, 1, kernel_size="3", stride="2", padding="1")
    r1 = b.n("ResidualBlock2d", 5, 1, out_channels=64, stride=1)
    r2 = b.n("ResidualBlock2d", 6, 1, out_channels=128, stride=2)
    r3 = b.n("ResidualBlock2d", 7, 1, out_channels=256, stride=2)
    r4 = b.n("ResidualBlock2d", 8, 1, out_channels=512, stride=2)
    head = b.n("ClassificationHead", 9, 1, num_classes=3, dropout=0.2)
    out = b.n("Output", 10, 1)
    b.chain(inp, stem, bn, act, pool, r1, r2, r3, r4, head, out)
    return g


def tiny_cnn() -> Graph:
    g = Graph()
    b = _B(g)
    inp = b.n("Input", 0, 1, shape="1, 128, 128")
    c1 = b.n("Conv2d", 1, 1, out_channels=16)
    a1 = b.n("ReLU", 2, 1)
    p1 = b.n("MaxPool2d", 3, 1)
    c2 = b.n("Conv2d", 4, 1, out_channels=32)
    a2 = b.n("ReLU", 5, 1)
    p2 = b.n("MaxPool2d", 6, 1)
    head = b.n("ClassificationHead", 7, 1, num_classes=2)
    out = b.n("Output", 8, 1)
    b.chain(inp, c1, a1, p1, c2, a2, p2, head, out)
    return g


def simple_detector() -> Graph:
    g = Graph()
    b = _B(g)
    inp = b.n("Input", 0, 1, shape="1, 256, 256")
    d0 = b.n("DoubleConv2d", 1, 1, out_channels=32)
    d1 = b.n("Down2d", 2, 1, out_channels=64)
    d2 = b.n("Down2d", 3, 1, out_channels=128)
    d3 = b.n("Down2d", 4, 1, out_channels=256)
    d4 = b.n("Down2d", 5, 1, out_channels=256)
    d5 = b.n("Down2d", 6, 1, out_channels=256)
    head = b.n("DetectionHead2d", 7, 1, num_classes=1,
               anchor_sizes="16, 32, 64", hidden_channels=256)
    out = b.n("Output", 8, 1)
    b.chain(inp, d0, d1, d2, d3, d4, d5, head, out)
    return g


TEMPLATES: List[Tuple[str, str, Callable[[], Graph]]] = [
    ("U-Net 2D (segmentation)",
     "Classic 4-level U-Net with skip connections · input 1×256×256", unet2d),
    ("Attention U-Net 2D (segmentation)",
     "U-Net with attention gates on the skip connections", attention_unet2d),
    ("U-Net 3D small (volume segmentation)",
     "2-level 3D U-Net for volumes · input 1×64×64×64", unet3d_small),
    ("ResNet-style classifier",
     "Conv stem + 4 residual stages + classification head · 3×224×224",
     resnet_classifier),
    ("Tiny CNN classifier",
     "Two conv/pool blocks + head · quick experiments", tiny_cnn),
    ("Simple detector (anchors)",
     "Down-sampling backbone + anchor detection head · stride 32",
     simple_detector),
]


def build(name: str) -> Graph:
    for title, _desc, fn in TEMPLATES:
        if title == name:
            g = fn()
            g.recompute()
            return g
    raise KeyError(name)
