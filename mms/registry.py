"""Layer registry: definitions, parameters, shape inference, parameter counting,
and code-generation hooks for every layer available in the node editor.

Shapes are tuples whose first element is the symbolic batch dimension `None`
(rendered as "N"). All other elements are positive ints, e.g. (None, 64, 128, 128).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

Shape = Tuple[Optional[int], ...]


class ShapeError(Exception):
    """Raised when a layer cannot accept its input shape(s)."""


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #

def parse_int_tuple(value: Any, dims: Optional[int] = None, name: str = "value",
                    allow_same: bool = False, allow_negative: bool = False):
    """Parse an int / 'a,b' string / tuple into a tuple of ints (or 'same')."""
    if allow_same and isinstance(value, str) and value.strip().lower() == "same":
        return "same"
    if isinstance(value, bool):
        raise ShapeError(f"{name}: expected number(s), got bool")
    if isinstance(value, int):
        t = (value,)
    elif isinstance(value, float):
        if not value.is_integer():
            raise ShapeError(f"{name}: expected integer, got {value}")
        t = (int(value),)
    elif isinstance(value, (list, tuple)):
        t = tuple(int(v) for v in value)
    elif isinstance(value, str):
        s = value.strip().strip("()[]").replace(" ", "")
        if not s:
            raise ShapeError(f"{name}: empty value")
        try:
            t = tuple(int(p) for p in s.split(",") if p != "")
        except ValueError:
            raise ShapeError(f"{name}: could not parse '{value}' as integers")
    else:
        raise ShapeError(f"{name}: unsupported value {value!r}")
    if not t:
        raise ShapeError(f"{name}: empty value")
    if not allow_negative and any(v < 0 for v in t):
        raise ShapeError(f"{name}: negative values not allowed ({t})")
    if dims is not None:
        if len(t) == 1:
            t = t * dims
        elif len(t) != dims:
            raise ShapeError(f"{name}: expected 1 or {dims} values, got {len(t)}")
    return t


def fmt_shape(shape: Optional[Shape]) -> str:
    if shape is None:
        return "?"
    return "(" + ", ".join("N" if d is None else str(d) for d in shape) + ")"


def spatial_dims(shape: Shape) -> int:
    """Number of spatial dims for an (N, C, *spatial) tensor."""
    return len(shape) - 2


def _check_min_ndim(shape: Shape, ndim: int, layer: str):
    if len(shape) != ndim:
        raise ShapeError(
            f"{layer} expects a {ndim}D tensor (N, C{', …' if ndim > 2 else ''}), "
            f"got {len(shape)}D {fmt_shape(shape)}")


def conv_out_len(L: int, k: int, s: int, p: int, d: int, ceil_mode: bool = False) -> int:
    num = L + 2 * p - d * (k - 1) - 1
    if num < 0:
        raise ShapeError(f"kernel {k} (dilation {d}) too large for size {L} with padding {p}")
    val = num / s + 1
    out = math.ceil(val) if ceil_mode else math.floor(val)
    if out <= 0:
        raise ShapeError(f"output spatial size would be {out} (input {L})")
    return int(out)


def _tuple_str(t) -> str:
    if isinstance(t, tuple) and len(t) == 1:
        return str(t[0])
    if isinstance(t, tuple) and len(set(t)) == 1:
        return str(t[0])
    return repr(tuple(t)) if isinstance(t, tuple) else str(t)


# --------------------------------------------------------------------------- #
# Definition dataclasses
# --------------------------------------------------------------------------- #

@dataclass
class ParamDef:
    name: str
    ptype: str                     # int | float | bool | choice | text
    default: Any
    choices: Optional[List[str]] = None
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    help: str = ""
    step: float = 1.0


@dataclass
class LayerDef:
    key: str
    title: str
    category: str
    params: List[ParamDef] = field(default_factory=list)
    n_inputs: int = 1                       # fixed input count unless variable_inputs
    variable_inputs: Optional[str] = None   # name of param controlling input count
    n_outputs: int = 1
    shape_fn: Callable[[List[Shape], Dict[str, Any]], Shape] = None
    # number of trainable parameters given input shapes + params (None = 0)
    count_fn: Optional[Callable[[List[Shape], Dict[str, Any]], int]] = None
    # __init__ constructor expression, e.g. "nn.Conv2d(12, 24, kernel_size=3)"
    ctor_fn: Optional[Callable[[List[Shape], Dict[str, Any]], str]] = None
    # forward expression for functional nodes, e.g. "torch.cat([a, b], dim=1)"
    fwd_fn: Optional[Callable[[List[str], Dict[str, Any], List[Shape]], str]] = None
    # name of a custom block class whose source must be emitted (see codegen_model)
    custom_class: Optional[str] = None
    summary_fn: Optional[Callable[[Dict[str, Any]], List[str]]] = None
    help: str = ""

    def defaults(self) -> Dict[str, Any]:
        return {p.name: p.default for p in self.params}

    def input_count(self, params: Dict[str, Any]) -> int:
        if self.variable_inputs:
            try:
                return max(1, int(params.get(self.variable_inputs, self.n_inputs)))
            except (TypeError, ValueError):
                return self.n_inputs
        return self.n_inputs

    def summary(self, params: Dict[str, Any]) -> List[str]:
        if self.summary_fn:
            try:
                return self.summary_fn(params)
            except Exception:
                return []
        out = []
        for p in self.params[:3]:
            out.append(f"{p.name}={params.get(p.name, p.default)}")
        return out


REGISTRY: Dict[str, LayerDef] = {}
CATEGORY_ORDER = [
    "Input / Output", "Convolution", "Pooling", "Normalization", "Activation",
    "Linear & Reshape", "Upsampling", "Merge", "Regularization",
    "Blocks (Composite)", "Task Heads",
]

CATEGORY_COLORS = {
    "Input / Output": "#2dd4bf",
    "Convolution": "#4f8cff",
    "Pooling": "#a78bfa",
    "Normalization": "#34d399",
    "Activation": "#fb7185",
    "Linear & Reshape": "#f59e0b",
    "Upsampling": "#38bdf8",
    "Merge": "#facc15",
    "Regularization": "#94a3b8",
    "Blocks (Composite)": "#e879f9",
    "Task Heads": "#ef4444",
}


def register(ld: LayerDef):
    REGISTRY[ld.key] = ld
    return ld


# --------------------------------------------------------------------------- #
# Input / Output
# --------------------------------------------------------------------------- #

def _input_shape_fn(_ins, params) -> Shape:
    t = parse_int_tuple(params.get("shape", "1, 256, 256"), name="shape")
    if len(t) < 2 or len(t) > 4:
        raise ShapeError("Input shape must be C,L / C,H,W / C,D,H,W (batch is implicit)")
    return (None,) + tuple(t)


register(LayerDef(
    key="Input", title="Input", category="Input / Output", n_inputs=0,
    params=[ParamDef("shape", "text", "1, 256, 256",
                     help="Tensor shape without batch: C,H,W (2D), C,D,H,W (3D) or C,L (1D)")],
    shape_fn=_input_shape_fn,
    summary_fn=lambda p: [f"shape=(N, {str(p.get('shape', '')).strip()})"],
    help="Source of the tensor. Batch dimension N is implicit.",
))

register(LayerDef(
    key="Output", title="Output", category="Input / Output", n_inputs=1, n_outputs=0,
    params=[],
    shape_fn=lambda ins, p: ins[0],
    summary_fn=lambda p: [],
    help="Marks the model output. The training pipeline expects exactly one.",
))


# --------------------------------------------------------------------------- #
# Convolutions
# --------------------------------------------------------------------------- #

def _conv_shape(dims):
    def fn(ins, p) -> Shape:
        x = ins[0]
        _check_min_ndim(x, dims + 2, f"Conv{dims}d")
        cin = x[1]
        groups = int(p.get("groups", 1))
        if groups < 1 or cin % groups:
            raise ShapeError(f"in_channels {cin} not divisible by groups {groups}")
        cout = int(p["out_channels"])
        if cout % groups:
            raise ShapeError(f"out_channels {cout} not divisible by groups {groups}")
        k = parse_int_tuple(p["kernel_size"], dims, "kernel_size")
        s = parse_int_tuple(p.get("stride", 1), dims, "stride")
        d = parse_int_tuple(p.get("dilation", 1), dims, "dilation")
        pad = parse_int_tuple(p.get("padding", 0), dims, "padding", allow_same=True)
        if pad == "same":
            if any(v != 1 for v in s):
                raise ShapeError("padding='same' requires stride 1")
            sp = x[2:]
        else:
            sp = tuple(conv_out_len(L, k[i], s[i], pad[i], d[i]) for i, L in enumerate(x[2:]))
        return (None, cout) + sp
    return fn


def _conv_count(dims):
    def fn(ins, p) -> int:
        cin = ins[0][1]
        cout = int(p["out_channels"])
        g = int(p.get("groups", 1))
        k = parse_int_tuple(p["kernel_size"], dims, "kernel_size")
        n = (cin // g) * cout * math.prod(k)
        if p.get("bias", True):
            n += cout
        return n
    return fn


def _conv_ctor(dims):
    def fn(ins, p) -> str:
        cin = ins[0][1]
        k = parse_int_tuple(p["kernel_size"], dims, "kernel_size")
        s = parse_int_tuple(p.get("stride", 1), dims, "stride")
        d = parse_int_tuple(p.get("dilation", 1), dims, "dilation")
        pad = parse_int_tuple(p.get("padding", 0), dims, "padding", allow_same=True)
        pad_s = "'same'" if pad == "same" else _tuple_str(pad)
        args = [str(cin), str(p["out_channels"]), f"kernel_size={_tuple_str(k)}"]
        if any(v != 1 for v in s):
            args.append(f"stride={_tuple_str(s)}")
        if pad != "same" and any(v != 0 for v in pad):
            args.append(f"padding={pad_s}")
        elif pad == "same":
            args.append("padding='same'")
        if any(v != 1 for v in d):
            args.append(f"dilation={_tuple_str(d)}")
        if int(p.get("groups", 1)) != 1:
            args.append(f"groups={p['groups']}")
        if not p.get("bias", True):
            args.append("bias=False")
        return f"nn.Conv{dims}d({', '.join(args)})"
    return fn


def _conv_summary(p):
    return [f"out={p.get('out_channels')}",
            f"k={p.get('kernel_size')} s={p.get('stride')} p={p.get('padding')}"]


for _d in (1, 2, 3):
    register(LayerDef(
        key=f"Conv{_d}d", title=f"Conv{_d}d", category="Convolution",
        params=[
            ParamDef("out_channels", "int", 32 if _d == 2 else 16, minimum=1, maximum=8192),
            ParamDef("kernel_size", "text", "3", help="int or comma list, e.g. 3 or 3,3"),
            ParamDef("stride", "text", "1"),
            ParamDef("padding", "text", "1", help="int, comma list or 'same' (stride 1)"),
            ParamDef("dilation", "text", "1"),
            ParamDef("groups", "int", 1, minimum=1, maximum=4096),
            ParamDef("bias", "bool", True),
        ],
        shape_fn=_conv_shape(_d), count_fn=_conv_count(_d), ctor_fn=_conv_ctor(_d),
        summary_fn=_conv_summary,
        help="in_channels is inferred automatically from the incoming tensor.",
    ))


def _convT_shape(dims):
    def fn(ins, p) -> Shape:
        x = ins[0]
        _check_min_ndim(x, dims + 2, f"ConvTranspose{dims}d")
        cin = x[1]
        g = int(p.get("groups", 1))
        if cin % g:
            raise ShapeError(f"in_channels {cin} not divisible by groups {g}")
        cout = int(p["out_channels"])
        if cout % g:
            raise ShapeError(f"out_channels {cout} not divisible by groups {g}")
        k = parse_int_tuple(p["kernel_size"], dims, "kernel_size")
        s = parse_int_tuple(p.get("stride", 1), dims, "stride")
        pad = parse_int_tuple(p.get("padding", 0), dims, "padding")
        op = parse_int_tuple(p.get("output_padding", 0), dims, "output_padding")
        d = parse_int_tuple(p.get("dilation", 1), dims, "dilation")
        sp = []
        for i, L in enumerate(x[2:]):
            if op[i] >= s[i] and op[i] >= d[i]:
                raise ShapeError("output_padding must be smaller than stride or dilation")
            out = (L - 1) * s[i] - 2 * pad[i] + d[i] * (k[i] - 1) + op[i] + 1
            if out <= 0:
                raise ShapeError(f"output spatial size would be {out}")
            sp.append(out)
        return (None, cout) + tuple(sp)
    return fn


def _convT_count(dims):
    def fn(ins, p) -> int:
        cin = ins[0][1]
        cout = int(p["out_channels"])
        g = int(p.get("groups", 1))
        k = parse_int_tuple(p["kernel_size"], dims, "kernel_size")
        n = cin * (cout // g) * math.prod(k)
        if p.get("bias", True):
            n += cout
        return n
    return fn


def _convT_ctor(dims):
    def fn(ins, p) -> str:
        cin = ins[0][1]
        k = parse_int_tuple(p["kernel_size"], dims, "kernel_size")
        s = parse_int_tuple(p.get("stride", 1), dims, "stride")
        pad = parse_int_tuple(p.get("padding", 0), dims, "padding")
        op = parse_int_tuple(p.get("output_padding", 0), dims, "output_padding")
        args = [str(cin), str(p["out_channels"]), f"kernel_size={_tuple_str(k)}",
                f"stride={_tuple_str(s)}"]
        if any(v != 0 for v in pad):
            args.append(f"padding={_tuple_str(pad)}")
        if any(v != 0 for v in op):
            args.append(f"output_padding={_tuple_str(op)}")
        if int(p.get("groups", 1)) != 1:
            args.append(f"groups={p['groups']}")
        if not p.get("bias", True):
            args.append("bias=False")
        return f"nn.ConvTranspose{dims}d({', '.join(args)})"
    return fn


for _d in (2, 3):
    register(LayerDef(
        key=f"ConvTranspose{_d}d", title=f"ConvTranspose{_d}d", category="Convolution",
        params=[
            ParamDef("out_channels", "int", 32 if _d == 2 else 16, minimum=1, maximum=8192),
            ParamDef("kernel_size", "text", "2"),
            ParamDef("stride", "text", "2"),
            ParamDef("padding", "text", "0"),
            ParamDef("output_padding", "text", "0"),
            ParamDef("dilation", "text", "1"),
            ParamDef("groups", "int", 1, minimum=1),
            ParamDef("bias", "bool", True),
        ],
        shape_fn=_convT_shape(_d), count_fn=_convT_count(_d), ctor_fn=_convT_ctor(_d),
        summary_fn=_conv_summary,
        help="Learned upsampling. k=2, s=2 doubles spatial size.",
    ))


def _dwsep_shape(ins, p) -> Shape:
    x = ins[0]
    _check_min_ndim(x, 4, "DepthwiseSeparableConv2d")
    k = parse_int_tuple(p["kernel_size"], 2, "kernel_size")
    s = parse_int_tuple(p.get("stride", 1), 2, "stride")
    pad = parse_int_tuple(p.get("padding", 1), 2, "padding")
    sp = tuple(conv_out_len(L, k[i], s[i], pad[i], 1) for i, L in enumerate(x[2:]))
    return (None, int(p["out_channels"])) + sp


register(LayerDef(
    key="DepthwiseSeparableConv2d", title="DWSeparableConv2d", category="Convolution",
    params=[
        ParamDef("out_channels", "int", 64, minimum=1),
        ParamDef("kernel_size", "text", "3"),
        ParamDef("stride", "text", "1"),
        ParamDef("padding", "text", "1"),
        ParamDef("bias", "bool", True),
    ],
    shape_fn=_dwsep_shape,
    count_fn=lambda ins, p: (
        ins[0][1] * math.prod(parse_int_tuple(p["kernel_size"], 2, "k"))
        + ins[0][1] * int(p["out_channels"])
        + (ins[0][1] + int(p["out_channels"]) if p.get("bias", True) else 0)),
    custom_class="DepthwiseSeparableConv2d",
    ctor_fn=lambda ins, p: (
        f"DepthwiseSeparableConv2d({ins[0][1]}, {p['out_channels']}, "
        f"kernel_size={_tuple_str(parse_int_tuple(p['kernel_size'], 2, 'k'))}, "
        f"stride={_tuple_str(parse_int_tuple(p.get('stride', 1), 2, 's'))}, "
        f"padding={_tuple_str(parse_int_tuple(p.get('padding', 1), 2, 'p'))}, "
        f"bias={bool(p.get('bias', True))})"),
    summary_fn=_conv_summary,
    help="Depthwise conv followed by a 1x1 pointwise conv (MobileNet style).",
))


# --------------------------------------------------------------------------- #
# Pooling
# --------------------------------------------------------------------------- #

def _pool_shape(dims, kind):
    def fn(ins, p) -> Shape:
        x = ins[0]
        _check_min_ndim(x, dims + 2, f"{kind}Pool{dims}d")
        k = parse_int_tuple(p["kernel_size"], dims, "kernel_size")
        s_raw = p.get("stride", "")
        s = k if (s_raw in ("", None, "auto")) else parse_int_tuple(s_raw, dims, "stride")
        pad = parse_int_tuple(p.get("padding", 0), dims, "padding")
        d = parse_int_tuple(p.get("dilation", 1), dims, "dilation") if kind == "Max" else (1,) * dims
        ceil = bool(p.get("ceil_mode", False))
        for i in range(dims):
            if pad[i] > k[i] // 2:
                raise ShapeError(f"padding ({pad[i]}) should be at most half of kernel size ({k[i]})")
        sp = tuple(conv_out_len(L, k[i], s[i], pad[i], d[i], ceil) for i, L in enumerate(x[2:]))
        return (None, x[1]) + sp
    return fn


def _pool_ctor(dims, kind):
    def fn(ins, p) -> str:
        k = parse_int_tuple(p["kernel_size"], dims, "kernel_size")
        s_raw = p.get("stride", "")
        args = [f"kernel_size={_tuple_str(k)}"]
        if s_raw not in ("", None, "auto"):
            args.append(f"stride={_tuple_str(parse_int_tuple(s_raw, dims, 'stride'))}")
        pad = parse_int_tuple(p.get("padding", 0), dims, "padding")
        if any(v != 0 for v in pad):
            args.append(f"padding={_tuple_str(pad)}")
        if kind == "Max":
            d = parse_int_tuple(p.get("dilation", 1), dims, "dilation")
            if any(v != 1 for v in d):
                args.append(f"dilation={_tuple_str(d)}")
        if p.get("ceil_mode", False):
            args.append("ceil_mode=True")
        return f"nn.{kind}Pool{dims}d({', '.join(args)})"
    return fn


for _kind in ("Max", "Avg"):
    for _d in (1, 2, 3):
        params = [
            ParamDef("kernel_size", "text", "2"),
            ParamDef("stride", "text", "auto", help="'auto' = same as kernel_size"),
            ParamDef("padding", "text", "0"),
            ParamDef("ceil_mode", "bool", False),
        ]
        if _kind == "Max":
            params.insert(3, ParamDef("dilation", "text", "1"))
        register(LayerDef(
            key=f"{_kind}Pool{_d}d", title=f"{_kind}Pool{_d}d", category="Pooling",
            params=params,
            shape_fn=_pool_shape(_d, _kind), ctor_fn=_pool_ctor(_d, _kind),
            summary_fn=lambda p: [f"k={p.get('kernel_size')} s={p.get('stride')}"],
        ))


def _adaptive_shape(dims, kind):
    def fn(ins, p) -> Shape:
        x = ins[0]
        _check_min_ndim(x, dims + 2, f"Adaptive{kind}Pool{dims}d")
        out = parse_int_tuple(p["output_size"], dims, "output_size")
        return (None, x[1]) + tuple(out)
    return fn


for _kind in ("Avg", "Max"):
    for _d in (2, 3):
        register(LayerDef(
            key=f"Adaptive{_kind}Pool{_d}d", title=f"Adaptive{_kind}Pool{_d}d",
            category="Pooling",
            params=[ParamDef("output_size", "text", "1")],
            shape_fn=_adaptive_shape(_d, _kind),
            ctor_fn=(lambda dd, kk: (lambda ins, p:
                     f"nn.Adaptive{kk}Pool{dd}d({_tuple_str(parse_int_tuple(p['output_size'], dd, 'output_size'))})"))(_d, _kind),
            summary_fn=lambda p: [f"out={p.get('output_size')}"],
        ))


def _gap_shape(dims):
    def fn(ins, p) -> Shape:
        x = ins[0]
        _check_min_ndim(x, dims + 2, f"GlobalAvgPool{dims}d")
        return (None, x[1])
    return fn


for _d in (2, 3):
    register(LayerDef(
        key=f"GlobalAvgPool{_d}d", title=f"GlobalAvgPool{_d}d", category="Pooling",
        params=[], shape_fn=_gap_shape(_d),
        fwd_fn=(lambda dd: (lambda ivs, p, ins:
                f"F.adaptive_avg_pool{dd}d({ivs[0]}, 1).flatten(1)"))(_d),
        summary_fn=lambda p: ["→ (N, C)"],
        help="Adaptive average pool to 1 followed by flatten. Output: (N, C).",
    ))


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #

def _norm_shape(ndim, layer):
    def fn(ins, p) -> Shape:
        x = ins[0]
        _check_min_ndim(x, ndim, layer)
        return x
    return fn


for _d, _nd in ((1, 3), (2, 4), (3, 5)):
    register(LayerDef(
        key=f"BatchNorm{_d}d", title=f"BatchNorm{_d}d", category="Normalization",
        params=[ParamDef("momentum", "float", 0.1, minimum=0.0, maximum=1.0, step=0.01),
                ParamDef("eps", "float", 1e-5, minimum=0.0, step=1e-6),
                ParamDef("affine", "bool", True)],
        shape_fn=_norm_shape(_nd, f"BatchNorm{_d}d"),
        count_fn=lambda ins, p: 2 * ins[0][1] if p.get("affine", True) else 0,
        ctor_fn=(lambda dd: (lambda ins, p:
                 f"nn.BatchNorm{dd}d({ins[0][1]}"
                 + (f", eps={p['eps']}" if float(p.get('eps', 1e-5)) != 1e-5 else "")
                 + (f", momentum={p['momentum']}" if float(p.get('momentum', 0.1)) != 0.1 else "")
                 + (", affine=False" if not p.get('affine', True) else "") + ")"))(_d),
        summary_fn=lambda p: [],
        help="num_features inferred from input channels.",
    ))

for _d, _nd in ((2, 4), (3, 5)):
    register(LayerDef(
        key=f"InstanceNorm{_d}d", title=f"InstanceNorm{_d}d", category="Normalization",
        params=[ParamDef("affine", "bool", True),
                ParamDef("track_running_stats", "bool", False)],
        shape_fn=_norm_shape(_nd, f"InstanceNorm{_d}d"),
        count_fn=lambda ins, p: 2 * ins[0][1] if p.get("affine", True) else 0,
        ctor_fn=(lambda dd: (lambda ins, p:
                 f"nn.InstanceNorm{dd}d({ins[0][1]}, affine={bool(p.get('affine', True))}"
                 + (", track_running_stats=True" if p.get('track_running_stats', False) else "")
                 + ")"))(_d),
        summary_fn=lambda p: [],
        help="Common for MRI: per-sample normalization. num_features inferred.",
    ))


def _gn_shape(ins, p) -> Shape:
    x = ins[0]
    if len(x) < 3:
        raise ShapeError("GroupNorm expects at least (N, C, …)")
    g = int(p["num_groups"])
    if g < 1 or x[1] % g:
        raise ShapeError(f"channels {x[1]} not divisible by num_groups {g}")
    return x


register(LayerDef(
    key="GroupNorm", title="GroupNorm", category="Normalization",
    params=[ParamDef("num_groups", "int", 8, minimum=1),
            ParamDef("affine", "bool", True)],
    shape_fn=_gn_shape,
    count_fn=lambda ins, p: 2 * ins[0][1] if p.get("affine", True) else 0,
    ctor_fn=lambda ins, p: (f"nn.GroupNorm({p['num_groups']}, {ins[0][1]}"
                            + (", affine=False" if not p.get('affine', True) else "") + ")"),
    summary_fn=lambda p: [f"groups={p.get('num_groups')}"],
))


def _ln_shape(ins, p) -> Shape:
    x = ins[0]
    if len(x) < 2:
        raise ShapeError("LayerNorm expects at least (N, F)")
    return x


register(LayerDef(
    key="LayerNorm", title="LayerNorm", category="Normalization",
    params=[ParamDef("elementwise_affine", "bool", True)],
    shape_fn=_ln_shape,
    count_fn=lambda ins, p: 2 * ins[0][-1] if p.get("elementwise_affine", True) else 0,
    ctor_fn=lambda ins, p: (f"nn.LayerNorm({ins[0][-1]}"
                            + (", elementwise_affine=False"
                               if not p.get('elementwise_affine', True) else "") + ")"),
    summary_fn=lambda p: ["over last dim"],
    help="Normalizes over the last dimension (inferred from input).",
))


# --------------------------------------------------------------------------- #
# Activations
# --------------------------------------------------------------------------- #

_ACTS = [
    ("ReLU", lambda p: "nn.ReLU(inplace=True)", []),
    ("LeakyReLU", lambda p: f"nn.LeakyReLU({float(p.get('negative_slope', 0.01))}, inplace=True)",
     [ParamDef("negative_slope", "float", 0.01, step=0.01)]),
    ("ELU", lambda p: f"nn.ELU(alpha={float(p.get('alpha', 1.0))}, inplace=True)",
     [ParamDef("alpha", "float", 1.0, step=0.1)]),
    ("GELU", lambda p: "nn.GELU()", []),
    ("SiLU", lambda p: "nn.SiLU(inplace=True)", []),
    ("Mish", lambda p: "nn.Mish(inplace=True)", []),
    ("Hardswish", lambda p: "nn.Hardswish(inplace=True)", []),
    ("Sigmoid", lambda p: "nn.Sigmoid()", []),
    ("Tanh", lambda p: "nn.Tanh()", []),
]

for _name, _ctor, _ps in _ACTS:
    register(LayerDef(
        key=_name, title=_name, category="Activation", params=list(_ps),
        shape_fn=lambda ins, p: ins[0],
        ctor_fn=(lambda c: (lambda ins, p: c(p)))(_ctor),
        summary_fn=lambda p: [],
    ))

register(LayerDef(
    key="PReLU", title="PReLU", category="Activation",
    params=[ParamDef("per_channel", "bool", False,
                     help="One learnable slope per channel instead of a single one")],
    shape_fn=lambda ins, p: ins[0],
    count_fn=lambda ins, p: ins[0][1] if p.get("per_channel", False) and len(ins[0]) > 1 else 1,
    ctor_fn=lambda ins, p: (f"nn.PReLU({ins[0][1]})" if p.get("per_channel", False)
                            else "nn.PReLU()"),
    summary_fn=lambda p: [],
))


def _softmax_shape(ins, p) -> Shape:
    x = ins[0]
    dim = int(p.get("dim", 1))
    if not (-len(x) <= dim < len(x)):
        raise ShapeError(f"dim {dim} out of range for {len(x)}D tensor")
    return x


register(LayerDef(
    key="Softmax", title="Softmax", category="Activation",
    params=[ParamDef("dim", "int", 1, minimum=-8, maximum=8)],
    shape_fn=_softmax_shape,
    ctor_fn=lambda ins, p: f"nn.Softmax(dim={int(p.get('dim', 1))})",
    summary_fn=lambda p: [f"dim={p.get('dim')}"],
))


# --------------------------------------------------------------------------- #
# Linear & Reshape
# --------------------------------------------------------------------------- #

def _linear_shape(ins, p) -> Shape:
    x = ins[0]
    if len(x) < 2:
        raise ShapeError("Linear expects at least (N, F)")
    return x[:-1] + (int(p["out_features"]),)


register(LayerDef(
    key="Linear", title="Linear", category="Linear & Reshape",
    params=[ParamDef("out_features", "int", 128, minimum=1, maximum=1 << 20),
            ParamDef("bias", "bool", True)],
    shape_fn=_linear_shape,
    count_fn=lambda ins, p: (ins[0][-1] * int(p["out_features"])
                             + (int(p["out_features"]) if p.get("bias", True) else 0)),
    ctor_fn=lambda ins, p: (f"nn.Linear({ins[0][-1]}, {p['out_features']}"
                            + (", bias=False" if not p.get("bias", True) else "") + ")"),
    summary_fn=lambda p: [f"out={p.get('out_features')}"],
    help="Acts on the last dimension; in_features inferred. Use Flatten first for (N, F).",
))


def _flatten_shape(ins, p) -> Shape:
    x = ins[0]
    start = int(p.get("start_dim", 1))
    end = int(p.get("end_dim", -1))
    n = len(x)
    if end < 0:
        end += n
    if start < 0:
        start += n
    if not (0 <= start <= end < n):
        raise ShapeError(f"invalid start_dim/end_dim for {n}D tensor")
    if start == 0:
        raise ShapeError("flattening the batch dimension is not supported here")
    mid = math.prod(d for d in x[start:end + 1])
    return x[:start] + (mid,) + x[end + 1:]


register(LayerDef(
    key="Flatten", title="Flatten", category="Linear & Reshape",
    params=[ParamDef("start_dim", "int", 1, minimum=1, maximum=8),
            ParamDef("end_dim", "int", -1, minimum=-8, maximum=8)],
    shape_fn=_flatten_shape,
    ctor_fn=lambda ins, p: (f"nn.Flatten({int(p.get('start_dim', 1))}, {int(p.get('end_dim', -1))})"
                            if (int(p.get('start_dim', 1)), int(p.get('end_dim', -1))) != (1, -1)
                            else "nn.Flatten()"),
    summary_fn=lambda p: [],
))


def _reshape_shape(ins, p) -> Shape:
    x = ins[0]
    t = parse_int_tuple(p["target_shape"], name="target_shape", allow_negative=True)
    if sum(1 for v in t if v == -1) > 1:
        raise ShapeError("at most one -1 allowed in target_shape")
    src = math.prod(x[1:])
    known = math.prod(v for v in t if v != -1)
    if -1 in t:
        if known == 0 or src % known:
            raise ShapeError(f"cannot infer -1: {src} not divisible by {known}")
        t = tuple(src // known if v == -1 else v for v in t)
    if math.prod(t) != src:
        raise ShapeError(f"target {t} has {math.prod(t)} elements, input has {src}")
    return (None,) + t


register(LayerDef(
    key="Reshape", title="Reshape", category="Linear & Reshape",
    params=[ParamDef("target_shape", "text", "-1",
                     help="Non-batch dims, e.g. '64, 8, 8' or '-1'")],
    shape_fn=_reshape_shape,
    fwd_fn=lambda ivs, p, ins: (
        f"{ivs[0]}.reshape({ivs[0]}.shape[0], "
        f"{', '.join(str(v) for v in parse_int_tuple(p['target_shape'], name='t', allow_negative=True))})"),
    summary_fn=lambda p: [f"→ (N, {p.get('target_shape')})"],
))


def _permute_shape(ins, p) -> Shape:
    x = ins[0]
    order = parse_int_tuple(p["dims"], name="dims")
    nb = len(x) - 1
    if sorted(order) != list(range(nb)):
        raise ShapeError(f"dims must be a permutation of 0..{nb - 1} (non-batch axes)")
    rest = x[1:]
    return (None,) + tuple(rest[i] for i in order)


register(LayerDef(
    key="Permute", title="Permute", category="Linear & Reshape",
    params=[ParamDef("dims", "text", "0, 1, 2",
                     help="Permutation of non-batch axes, e.g. '1, 2, 0'")],
    shape_fn=_permute_shape,
    fwd_fn=lambda ivs, p, ins: (
        f"{ivs[0]}.permute(0, "
        f"{', '.join(str(v + 1) for v in parse_int_tuple(p['dims'], name='dims'))}).contiguous()"),
    summary_fn=lambda p: [f"dims={p.get('dims')}"],
))


# --------------------------------------------------------------------------- #
# Regularization
# --------------------------------------------------------------------------- #

for _key, _ctor_name, _nd in (("Dropout", "Dropout", 2),
                              ("Dropout2d", "Dropout2d", 4),
                              ("Dropout3d", "Dropout3d", 5)):
    register(LayerDef(
        key=_key, title=_key, category="Regularization",
        params=[ParamDef("p", "float", 0.5, minimum=0.0, maximum=0.99, step=0.05)],
        shape_fn=_norm_shape(_nd, _key) if _key != "Dropout" else (lambda ins, p: ins[0]),
        ctor_fn=(lambda nm: (lambda ins, p: f"nn.{nm}(p={float(p.get('p', 0.5))})"))(_ctor_name),
        summary_fn=lambda p: [f"p={p.get('p')}"],
    ))


# --------------------------------------------------------------------------- #
# Upsampling
# --------------------------------------------------------------------------- #

def _upsample_shape(ins, p) -> Shape:
    x = ins[0]
    if len(x) < 3:
        raise ShapeError("Upsample expects (N, C, …)")
    nd = spatial_dims(x)
    mode = p.get("mode", "nearest")
    valid = {1: ("nearest", "linear"), 2: ("nearest", "bilinear", "bicubic"),
             3: ("nearest", "trilinear")}[nd]
    if mode not in valid:
        raise ShapeError(f"mode '{mode}' invalid for {nd}D spatial input (use {'/'.join(valid)})")
    size_raw = str(p.get("size", "")).strip()
    if size_raw and size_raw.lower() != "auto":
        out = parse_int_tuple(size_raw, nd, "size")
        return (None, x[1]) + tuple(out)
    sf = float(p.get("scale_factor", 2.0))
    if sf <= 0:
        raise ShapeError("scale_factor must be > 0")
    sp = tuple(int(math.floor(L * sf)) for L in x[2:])
    if any(v <= 0 for v in sp):
        raise ShapeError("scale_factor produces empty spatial size")
    return (None, x[1]) + sp


def _upsample_ctor(ins, p) -> str:
    mode = p.get("mode", "nearest")
    size_raw = str(p.get("size", "")).strip()
    align = ", align_corners=False" if mode not in ("nearest",) else ""
    if size_raw and size_raw.lower() != "auto":
        nd = spatial_dims(ins[0])
        out = parse_int_tuple(size_raw, nd, "size")
        return f"nn.Upsample(size={_tuple_str(out)}, mode='{mode}'{align})"
    return f"nn.Upsample(scale_factor={float(p.get('scale_factor', 2.0))}, mode='{mode}'{align})"


register(LayerDef(
    key="Upsample", title="Upsample", category="Upsampling",
    params=[ParamDef("scale_factor", "float", 2.0, minimum=0.1, maximum=16.0, step=0.5),
            ParamDef("size", "text", "auto", help="explicit output size overrides scale_factor"),
            ParamDef("mode", "choice", "nearest",
                     choices=["nearest", "bilinear", "trilinear", "bicubic", "linear"])],
    shape_fn=_upsample_shape, ctor_fn=_upsample_ctor,
    summary_fn=lambda p: [f"x{p.get('scale_factor')} {p.get('mode')}"],
))


def _pixshuf_shape(ins, p) -> Shape:
    x = ins[0]
    _check_min_ndim(x, 4, "PixelShuffle")
    r = int(p["upscale_factor"])
    if x[1] % (r * r):
        raise ShapeError(f"channels {x[1]} not divisible by r²={r * r}")
    return (None, x[1] // (r * r), x[2] * r, x[3] * r)


register(LayerDef(
    key="PixelShuffle", title="PixelShuffle", category="Upsampling",
    params=[ParamDef("upscale_factor", "int", 2, minimum=2, maximum=8)],
    shape_fn=_pixshuf_shape,
    ctor_fn=lambda ins, p: f"nn.PixelShuffle({int(p['upscale_factor'])})",
    summary_fn=lambda p: [f"r={p.get('upscale_factor')}"],
))


# --------------------------------------------------------------------------- #
# Merge
# --------------------------------------------------------------------------- #

def _concat_shape(ins, p) -> Shape:
    if len(ins) < 2:
        raise ShapeError("Concat needs at least 2 inputs")
    dim = int(p.get("dim", 1))
    n = len(ins[0])
    if dim < 0:
        dim += n
    if not (1 <= dim < n):
        raise ShapeError(f"dim {p.get('dim')} out of range (batch concat not supported)")
    for i, s in enumerate(ins[1:], 2):
        if len(s) != n:
            raise ShapeError(f"input {i} has {len(s)}D, expected {n}D")
        for ax in range(1, n):
            if ax != dim and s[ax] != ins[0][ax]:
                raise ShapeError(
                    f"input {i} mismatch on axis {ax}: {s[ax]} vs {ins[0][ax]} "
                    f"(all axes except dim={dim} must match)")
    total = sum(s[dim] for s in ins)
    out = list(ins[0])
    out[dim] = total
    return tuple(out)


register(LayerDef(
    key="Concat", title="Concat", category="Merge",
    params=[ParamDef("num_inputs", "int", 2, minimum=2, maximum=6),
            ParamDef("dim", "int", 1, minimum=1, maximum=7)],
    n_inputs=2, variable_inputs="num_inputs",
    shape_fn=_concat_shape,
    fwd_fn=lambda ivs, p, ins: f"torch.cat([{', '.join(ivs)}], dim={int(p.get('dim', 1))})",
    summary_fn=lambda p: [f"{p.get('num_inputs')} inputs, dim={p.get('dim')}"],
    help="Skip connections: concatenate along channels (dim=1).",
))


def _same_shape_merge(op_name):
    def fn(ins, p) -> Shape:
        if len(ins) < 2:
            raise ShapeError(f"{op_name} needs at least 2 inputs")
        for i, s in enumerate(ins[1:], 2):
            if s != ins[0]:
                raise ShapeError(
                    f"input {i} shape {fmt_shape(s)} != input 1 shape {fmt_shape(ins[0])}")
        return ins[0]
    return fn


register(LayerDef(
    key="Add", title="Add", category="Merge",
    params=[ParamDef("num_inputs", "int", 2, minimum=2, maximum=4)],
    n_inputs=2, variable_inputs="num_inputs",
    shape_fn=_same_shape_merge("Add"),
    fwd_fn=lambda ivs, p, ins: " + ".join(ivs),
    summary_fn=lambda p: ["element-wise sum"],
    help="Residual connections: element-wise sum (shapes must match).",
))

register(LayerDef(
    key="Multiply", title="Multiply", category="Merge",
    params=[],
    n_inputs=2,
    shape_fn=_same_shape_merge("Multiply"),
    fwd_fn=lambda ivs, p, ins: " * ".join(ivs),
    summary_fn=lambda p: ["element-wise product"],
))


# --------------------------------------------------------------------------- #
# Composite blocks (custom classes emitted by codegen_model)
# --------------------------------------------------------------------------- #

_NORM_CHOICES = ["batch", "instance", "group", "none"]
_ACT_CHOICES = ["relu", "leakyrelu", "gelu", "silu"]


def _doubleconv_count(dims):
    def fn(ins, p) -> int:
        cin, cout = ins[0][1], int(p["out_channels"])
        mid = int(p.get("mid_channels", 0)) or cout
        k = 3 ** dims
        n = cin * mid * k + mid * cout * k          # convs (bias=False)
        if p.get("norm", "batch") != "none":
            n += 2 * mid + 2 * cout
        return n
    return fn


def _block_spatial_same(dims, name, cout_key="out_channels"):
    def fn(ins, p) -> Shape:
        x = ins[0]
        _check_min_ndim(x, dims + 2, name)
        if p.get("norm", "batch") == "group" and int(p[cout_key]) % 8:
            raise ShapeError("group norm here uses 8 groups: out_channels must be divisible by 8")
        return (None, int(p[cout_key])) + x[2:]
    return fn


for _d in (2, 3):
    register(LayerDef(
        key=f"DoubleConv{_d}d", title=f"DoubleConv{_d}d", category="Blocks (Composite)",
        params=[ParamDef("out_channels", "int", 64 if _d == 2 else 32, minimum=1),
                ParamDef("mid_channels", "int", 0, minimum=0,
                         help="0 = same as out_channels"),
                ParamDef("norm", "choice", "batch", choices=_NORM_CHOICES),
                ParamDef("activation", "choice", "relu", choices=_ACT_CHOICES)],
        shape_fn=_block_spatial_same(_d, f"DoubleConv{_d}d"),
        count_fn=_doubleconv_count(_d),
        custom_class=f"DoubleConv{_d}d",
        ctor_fn=(lambda dd: (lambda ins, p:
                 f"DoubleConv{dd}d({ins[0][1]}, {p['out_channels']}, "
                 f"mid_channels={int(p.get('mid_channels', 0)) or None}, "
                 f"norm='{p.get('norm', 'batch')}', act='{p.get('activation', 'relu')}')"))(_d),
        summary_fn=lambda p: [f"out={p.get('out_channels')}",
                              f"{p.get('norm')}+{p.get('activation')}"],
        help="(Conv3x3 → Norm → Act) × 2. The classic U-Net building block.",
    ))


def _down_shape(dims):
    def fn(ins, p) -> Shape:
        x = ins[0]
        _check_min_ndim(x, dims + 2, f"Down{dims}d")
        if any(L < 2 for L in x[2:]):
            raise ShapeError("spatial size too small to halve")
        sp = tuple(L // 2 for L in x[2:])
        return (None, int(p["out_channels"])) + sp
    return fn


for _d in (2, 3):
    register(LayerDef(
        key=f"Down{_d}d", title=f"Down{_d}d (encoder)", category="Blocks (Composite)",
        params=[ParamDef("out_channels", "int", 128 if _d == 2 else 64, minimum=1),
                ParamDef("norm", "choice", "batch", choices=_NORM_CHOICES),
                ParamDef("activation", "choice", "relu", choices=_ACT_CHOICES)],
        shape_fn=_down_shape(_d),
        count_fn=_doubleconv_count(_d),
        custom_class=f"Down{_d}d",
        ctor_fn=(lambda dd: (lambda ins, p:
                 f"Down{dd}d({ins[0][1]}, {p['out_channels']}, "
                 f"norm='{p.get('norm', 'batch')}', act='{p.get('activation', 'relu')}')"))(_d),
        summary_fn=lambda p: [f"out={p.get('out_channels')}", "↓2 + DoubleConv"],
        help="MaxPool(2) followed by DoubleConv. Halves spatial size.",
    ))


def _up_shape(dims):
    def fn(ins, p) -> Shape:
        if len(ins) != 2:
            raise ShapeError("Up block needs 2 inputs: [0]=from deeper layer, [1]=skip")
        x, skip = ins
        _check_min_ndim(x, dims + 2, f"Up{dims}d")
        _check_min_ndim(skip, dims + 2, f"Up{dims}d (skip)")
        for a, b in zip(x[2:], skip[2:]):
            if not (a <= b <= 2 * a + 2):
                raise ShapeError(
                    f"skip spatial {skip[2:]} should be ~2× the deep input {x[2:]}")
        if p.get("mode", "transpose") == "transpose" and x[1] % 2:
            raise ShapeError("transpose mode halves channels: deep input channels must be even")
        return (None, int(p["out_channels"])) + skip[2:]
    return fn


def _up_count(dims):
    def fn(ins, p) -> int:
        x, skip = ins
        cout = int(p["out_channels"])
        k3 = 3 ** dims
        if p.get("mode", "transpose") == "transpose":
            up = x[1] * (x[1] // 2) * (2 ** dims) + x[1] // 2
            conv_in = x[1] // 2 + skip[1]
        else:
            up = 0
            conv_in = x[1] + skip[1]
        n = conv_in * cout * k3 + cout * cout * k3
        if p.get("norm", "batch") != "none":
            n += 4 * cout
        return up + n
    return fn


for _d in (2, 3):
    register(LayerDef(
        key=f"Up{_d}d", title=f"Up{_d}d (decoder)", category="Blocks (Composite)",
        params=[ParamDef("out_channels", "int", 64 if _d == 2 else 32, minimum=1),
                ParamDef("mode", "choice", "transpose", choices=["transpose", "interpolate"]),
                ParamDef("norm", "choice", "batch", choices=_NORM_CHOICES),
                ParamDef("activation", "choice", "relu", choices=_ACT_CHOICES)],
        n_inputs=2,
        shape_fn=_up_shape(_d), count_fn=_up_count(_d),
        custom_class=f"Up{_d}d",
        ctor_fn=(lambda dd: (lambda ins, p:
                 f"Up{dd}d({ins[0][1]}, {ins[1][1]}, {p['out_channels']}, "
                 f"mode='{p.get('mode', 'transpose')}', norm='{p.get('norm', 'batch')}', "
                 f"act='{p.get('activation', 'relu')}')"))(_d),
        summary_fn=lambda p: [f"out={p.get('out_channels')}",
                              f"↑2 ({p.get('mode')}) + concat"],
        help="Input 1: deep features. Input 2: encoder skip. Upsamples, pads to match, "
             "concatenates, then DoubleConv.",
    ))


def _res_shape(ins, p) -> Shape:
    x = ins[0]
    _check_min_ndim(x, 4, "ResidualBlock2d")
    s = int(p.get("stride", 1))
    sp = tuple(conv_out_len(L, 3, s, 1, 1) for L in x[2:])
    return (None, int(p["out_channels"])) + sp


def _res_count(ins, p) -> int:
    cin, cout = ins[0][1], int(p["out_channels"])
    s = int(p.get("stride", 1))
    n = cin * cout * 9 + cout * cout * 9 + 4 * cout
    if s != 1 or cin != cout:
        n += cin * cout + 2 * cout
    return n


register(LayerDef(
    key="ResidualBlock2d", title="ResidualBlock2d", category="Blocks (Composite)",
    params=[ParamDef("out_channels", "int", 64, minimum=1),
            ParamDef("stride", "int", 1, minimum=1, maximum=4),
            ParamDef("norm", "choice", "batch", choices=_NORM_CHOICES)],
    shape_fn=_res_shape, count_fn=_res_count,
    custom_class="ResidualBlock2d",
    ctor_fn=lambda ins, p: (f"ResidualBlock2d({ins[0][1]}, {p['out_channels']}, "
                            f"stride={int(p.get('stride', 1))}, norm='{p.get('norm', 'batch')}')"),
    summary_fn=lambda p: [f"out={p.get('out_channels')} s={p.get('stride')}"],
    help="Two 3×3 convs with identity/projection shortcut (ResNet basic block).",
))


def _se_shape(ins, p) -> Shape:
    x = ins[0]
    _check_min_ndim(x, 4, "SEBlock2d")
    r = int(p.get("reduction", 16))
    if x[1] < r:
        raise ShapeError(f"channels {x[1]} smaller than reduction {r}")
    return x


register(LayerDef(
    key="SEBlock2d", title="SEBlock2d", category="Blocks (Composite)",
    params=[ParamDef("reduction", "int", 16, minimum=1, maximum=64)],
    shape_fn=_se_shape,
    count_fn=lambda ins, p: 2 * ins[0][1] * max(1, ins[0][1] // int(p.get("reduction", 16))),
    custom_class="SEBlock2d",
    ctor_fn=lambda ins, p: f"SEBlock2d({ins[0][1]}, reduction={int(p.get('reduction', 16))})",
    summary_fn=lambda p: [f"r={p.get('reduction')}"],
    help="Squeeze-and-Excitation channel attention. Shape preserved.",
))


def _attgate_shape(ins, p) -> Shape:
    if len(ins) != 2:
        raise ShapeError("AttentionGate needs 2 inputs: [0]=gate (deeper), [1]=skip")
    g, x = ins
    _check_min_ndim(g, 4, "AttentionGate2d (gate)")
    _check_min_ndim(x, 4, "AttentionGate2d (skip)")
    return x


register(LayerDef(
    key="AttentionGate2d", title="AttentionGate2d", category="Blocks (Composite)",
    params=[ParamDef("inter_channels", "int", 0, minimum=0,
                     help="0 = skip_channels // 2")],
    n_inputs=2,
    shape_fn=_attgate_shape,
    count_fn=lambda ins, p: (
        (lambda gi, xi, ii: gi * ii + ii + xi * ii + ii + ii + 1)(
            ins[0][1], ins[1][1],
            int(p.get("inter_channels", 0)) or max(1, ins[1][1] // 2))),
    custom_class="AttentionGate2d",
    ctor_fn=lambda ins, p: (f"AttentionGate2d({ins[0][1]}, {ins[1][1]}, "
                            f"{int(p.get('inter_channels', 0)) or max(1, ins[1][1] // 2)})"),
    summary_fn=lambda p: ["gates the skip path"],
    help="Attention U-Net gate. Input 1: gating signal (deeper). Input 2: skip. "
         "Output: re-weighted skip features (same shape as input 2).",
))


# --------------------------------------------------------------------------- #
# Task heads
# --------------------------------------------------------------------------- #

def _seghead_shape(dims):
    def fn(ins, p) -> Shape:
        x = ins[0]
        _check_min_ndim(x, dims + 2, f"SegmentationHead{dims}d")
        return (None, int(p["num_classes"])) + x[2:]
    return fn


for _d in (2, 3):
    register(LayerDef(
        key=f"SegmentationHead{_d}d", title=f"SegmentationHead{_d}d", category="Task Heads",
        params=[ParamDef("num_classes", "int", 2, minimum=1, maximum=512,
                         help="1 = binary (sigmoid), ≥2 = multiclass (softmax in the loss)")],
        shape_fn=_seghead_shape(_d),
        count_fn=lambda ins, p: ins[0][1] * int(p["num_classes"]) + int(p["num_classes"]),
        ctor_fn=(lambda dd: (lambda ins, p:
                 f"nn.Conv{dd}d({ins[0][1]}, {p['num_classes']}, kernel_size=1)"))(_d),
        summary_fn=lambda p: [f"classes={p.get('num_classes')}", "1×1 conv → logits"],
        help="Produces per-pixel class logits. Keep raw logits: losses apply the activation.",
    ))


def _clshead_shape(ins, p) -> Shape:
    x = ins[0]
    if len(x) not in (2, 4, 5):
        raise ShapeError("ClassificationHead expects (N, F), (N, C, H, W) or (N, C, D, H, W)")
    return (None, int(p["num_classes"]))


register(LayerDef(
    key="ClassificationHead", title="ClassificationHead", category="Task Heads",
    params=[ParamDef("num_classes", "int", 2, minimum=2, maximum=10000),
            ParamDef("dropout", "float", 0.2, minimum=0.0, maximum=0.95, step=0.05),
            ParamDef("hidden", "int", 0, minimum=0,
                     help="0 = single linear layer; otherwise adds a hidden layer")],
    shape_fn=_clshead_shape,
    count_fn=lambda ins, p: (
        (lambda fin, h, c: (fin * h + h + h * c + c) if h else (fin * c + c))(
            ins[0][1] if len(ins[0]) > 2 else ins[0][-1],
            int(p.get("hidden", 0)), int(p["num_classes"]))),
    custom_class="ClassificationHead",
    ctor_fn=lambda ins, p: (
        f"ClassificationHead({ins[0][1] if len(ins[0]) > 2 else ins[0][-1]}, "
        f"{p['num_classes']}, dropout={float(p.get('dropout', 0.2))}, "
        f"hidden={int(p.get('hidden', 0))}, spatial={len(ins[0]) > 2}, "
        f"dims={max(2, len(ins[0]) - 2)})"),
    summary_fn=lambda p: [f"classes={p.get('num_classes')}",
                          "GAP → dropout → linear"],
    help="Global-average-pools spatial input automatically, then classifies. Outputs logits.",
))


def _dethead_shape(ins, p) -> Shape:
    x = ins[0]
    _check_min_ndim(x, 4, "DetectionHead2d")
    anchors = parse_int_tuple(p.get("anchor_sizes", "16, 32, 64"), name="anchor_sizes")
    A = len(anchors)
    C = int(p["num_classes"])
    return (None, A * (5 + C)) + x[2:]


register(LayerDef(
    key="DetectionHead2d", title="DetectionHead2d", category="Task Heads",
    params=[ParamDef("num_classes", "int", 1, minimum=1, maximum=500),
            ParamDef("anchor_sizes", "text", "16, 32, 64",
                     help="Square anchor sizes in input pixels, comma separated"),
            ParamDef("hidden_channels", "int", 256, minimum=8)],
    shape_fn=_dethead_shape,
    count_fn=lambda ins, p: (
        (lambda cin, h, A, C: cin * h * 9 + h + h * A * (5 + C) + A * (5 + C))(
            ins[0][1], int(p.get("hidden_channels", 256)),
            len(parse_int_tuple(p.get("anchor_sizes", "16, 32, 64"), name="a")),
            int(p["num_classes"]))),
    custom_class="DetectionHead2d",
    ctor_fn=lambda ins, p: (
        f"DetectionHead2d({ins[0][1]}, num_classes={p['num_classes']}, "
        f"num_anchors={len(parse_int_tuple(p.get('anchor_sizes', '16, 32, 64'), name='a'))}, "
        f"hidden={int(p.get('hidden_channels', 256))})"),
    summary_fn=lambda p: [f"classes={p.get('num_classes')}",
                          f"anchors={p.get('anchor_sizes')}"],
    help="Single-scale anchor-based head (YOLO-style baseline). Output per anchor: "
         "tx, ty, tw, th, objectness, class logits.",
))


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #

def layers_by_category() -> Dict[str, List[LayerDef]]:
    out: Dict[str, List[LayerDef]] = {c: [] for c in CATEGORY_ORDER}
    for ld in REGISTRY.values():
        out.setdefault(ld.category, []).append(ld)
    return out


def get(key: str) -> LayerDef:
    if key not in REGISTRY:
        raise KeyError(f"unknown layer '{key}'")
    return REGISTRY[key]
