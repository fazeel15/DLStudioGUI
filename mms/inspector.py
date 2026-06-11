"""Model Inspector tab: load an existing PyTorch model with a user-supplied
snippet, trace it (torch.fx with shape propagation; forward-hook fallback) and
display the architecture as a flowchart with the tensor shape after each layer.

torch is imported lazily so the rest of the app works without it installed.
"""

from __future__ import annotations

import os
import sys
import traceback
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QFileDialog,
                               QFormLayout, QGraphicsItem, QGraphicsPathItem,
                               QGraphicsScene, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
                               QPushButton, QSplitter, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from .editor import GraphView, bezier_path

DEFAULT_CODE = '''# Build or load your model here. The variable `model` must hold an
# nn.Module when this snippet finishes. The working directory above is added
# to sys.path, so you can import your own files. Examples:

# --- a torchvision model ---------------------------------------------------
# import torchvision
# model = torchvision.models.resnet18(weights=None)

# --- your own file (my_model.py in the working directory) -------------------
# from my_model import MyUNet
# model = MyUNet(in_channels=1, num_classes=3)

# --- a Medical Model Studio export ------------------------------------------
# from model import build_model
# model = build_model()

# --- load trained weights ----------------------------------------------------
# import torch
# state = torch.load("best.pt", map_location="cpu")
# model.load_state_dict(state["model"] if "model" in state else state)

import torch.nn as nn
model = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 4),
)
'''


# --------------------------------------------------------------------------- #
@dataclass
class TNode:
    id: int
    title: str
    detail: str = ""
    shape: str = "?"
    params: int = 0
    color: str = "#4f8cff"
    layer: int = 0
    x: float = 0.0
    y: float = 0.0
    error: bool = False


@dataclass
class TraceResult:
    nodes: List[TNode] = field(default_factory=list)
    edges: List[Tuple[int, int]] = field(default_factory=list)
    method: str = ""
    total_params: int = 0


def _color_for(name: str) -> str:
    n = name.lower()
    if "conv" in n:
        return "#4f8cff"
    if any(k in n for k in ("batchnorm", "groupnorm", "layernorm",
                            "instancenorm", "norm")):
        return "#34d399"
    if any(k in n for k in ("relu", "gelu", "silu", "sigmoid", "tanh",
                            "elu", "mish", "softmax", "hardswish", "prelu",
                            "leaky")):
        return "#fb7185"
    if "pool" in n:
        return "#a78bfa"
    if "linear" in n or "flatten" in n or "reshape" in n or "view" in n:
        return "#f59e0b"
    if any(k in n for k in ("upsample", "pixelshuffle", "interpolate",
                            "transpose")):
        return "#38bdf8"
    if any(k in n for k in ("cat", "add", "mul", "concat")):
        return "#facc15"
    if "dropout" in n:
        return "#94a3b8"
    if "input" in n or "output" in n or "placeholder" in n:
        return "#2dd4bf"
    return "#7c8493"


def _fmt_shape(s) -> str:
    try:
        items = []
        for i, v in enumerate(tuple(s)):
            items.append("N" if i == 0 else str(int(v)))
        return "(" + ", ".join(items) + ")"
    except Exception:
        return str(s)


def _param_count(mod) -> int:
    try:
        return sum(p.numel() for p in mod.parameters() if p.requires_grad)
    except Exception:
        return 0


# --------------------------------------------------------------------------- #
def trace_model(model, input_shape: Tuple[int, ...]) -> TraceResult:
    """Try torch.fx symbolic trace + ShapeProp; fall back to forward hooks."""
    import torch
    model = model.eval()
    try:
        return _fx_trace(model, input_shape)
    except Exception as fx_err:
        try:
            res = _hook_trace(model, input_shape)
            res.method += "  (fx tracing failed: %s)" % _short(str(fx_err))
            return res
        except Exception as hook_err:
            raise RuntimeError(
                "Could not trace the model.\n\n"
                "torch.fx error: %s\n\nforward-hook error: %s"
                % (_short(str(fx_err), 300), _short(str(hook_err), 300)))


def _short(s: str, n: int = 120) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + "…"


def _fx_trace(model, input_shape) -> TraceResult:
    import torch
    from torch.fx import symbolic_trace
    from torch.fx.passes.shape_prop import ShapeProp

    gm = symbolic_trace(model)
    example = torch.randn(*input_shape)
    ShapeProp(gm).propagate(example)

    res = TraceResult(method="torch.fx symbolic trace + shape propagation")
    modules = dict(gm.named_modules())
    id_of: Dict[str, int] = {}

    def shape_of(node) -> str:
        tm = node.meta.get("tensor_meta")
        if tm is None:
            return "?"
        if hasattr(tm, "shape"):
            return _fmt_shape(tm.shape)
        if isinstance(tm, (list, tuple)):
            parts = [_fmt_shape(t.shape) for t in tm if hasattr(t, "shape")]
            return ", ".join(parts) if parts else "?"
        return "?"

    for fxn in gm.graph.nodes:
        nid = len(res.nodes)
        id_of[fxn.name] = nid
        if fxn.op == "placeholder":
            res.nodes.append(TNode(nid, "Input", shape=shape_of(fxn),
                                   color=_color_for("input")))
        elif fxn.op == "output":
            res.nodes.append(TNode(nid, "Output", shape=shape_of(fxn),
                                   color=_color_for("output")))
        elif fxn.op == "call_module":
            mod = modules.get(fxn.target)
            cls = type(mod).__name__ if mod is not None else str(fxn.target)
            detail = ""
            if mod is not None:
                r = repr(mod).split("\n")[0]
                detail = _short(r[r.find("("):] if "(" in r else "", 64)
            res.nodes.append(TNode(nid, cls, detail=str(fxn.target),
                                   shape=shape_of(fxn),
                                   params=_param_count(mod) if mod else 0,
                                   color=_color_for(cls)))
            if detail:
                res.nodes[-1].detail = detail + "  ·  " + str(fxn.target)
        elif fxn.op in ("call_function", "call_method"):
            name = getattr(fxn.target, "__name__", str(fxn.target))
            res.nodes.append(TNode(nid, name, detail="functional",
                                   shape=shape_of(fxn),
                                   color=_color_for(name)))
        else:  # get_attr etc.
            res.nodes.append(TNode(nid, str(fxn.target), detail=fxn.op,
                                   shape=shape_of(fxn), color="#7c8493"))
        for arg in fxn.all_input_nodes:
            if arg.name in id_of:
                res.edges.append((id_of[arg.name], nid))

    res.total_params = _param_count(model)
    _layout(res)
    return res


def _hook_trace(model, input_shape) -> TraceResult:
    """Execution-order chain of leaf modules via forward hooks."""
    import torch

    res = TraceResult(method="forward hooks (execution order)")
    records = []
    handles = []

    leaves = [(name, m) for name, m in model.named_modules()
              if not any(True for _ in m.children())]
    for name, m in leaves:
        def hook(mod, inp, out, _name=name):
            shape = "?"
            t = out
            if isinstance(out, (tuple, list)) and out:
                t = out[0]
            if hasattr(t, "shape"):
                shape = _fmt_shape(t.shape)
            records.append((_name, type(mod).__name__, shape,
                            _param_count(mod),
                            _short(repr(mod).split("\n")[0], 64)))
        handles.append(m.register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(torch.randn(*input_shape))
    finally:
        for h in handles:
            h.remove()

    inp = TNode(0, "Input", shape=_fmt_shape(input_shape),
                color=_color_for("input"))
    res.nodes.append(inp)
    prev = 0
    for name, cls, shape, params, detail in records:
        nid = len(res.nodes)
        res.nodes.append(TNode(nid, cls, detail=f"{detail}  ·  {name}",
                               shape=shape, params=params,
                               color=_color_for(cls)))
        res.edges.append((prev, nid))
        prev = nid
    out = TNode(len(res.nodes), "Output",
                shape=res.nodes[-1].shape if records else "?",
                color=_color_for("output"))
    res.nodes.append(out)
    res.edges.append((prev, out.id))
    res.total_params = _param_count(model)
    _layout(res)
    return res


def _layout(res: TraceResult):
    """Layered DAG layout: layer = longest path from any source."""
    n = len(res.nodes)
    preds: Dict[int, List[int]] = {i: [] for i in range(n)}
    succs: Dict[int, List[int]] = {i: [] for i in range(n)}
    for a, b in res.edges:
        preds[b].append(a)
        succs[a].append(b)
    layer = [0] * n
    indeg = {i: len(preds[i]) for i in range(n)}
    ready = [i for i in range(n) if indeg[i] == 0]
    order = []
    while ready:
        i = ready.pop(0)
        order.append(i)
        for j in succs[i]:
            layer[j] = max(layer[j], layer[i] + 1)
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(j)
    by_layer: Dict[int, List[int]] = {}
    for i in order:
        by_layer.setdefault(layer[i], []).append(i)
    ys: Dict[int, float] = {}
    for L in sorted(by_layer):
        ids = by_layer[L]
        ids.sort(key=lambda i: (sum(ys.get(p, 0.0) for p in preds[i]) /
                                len(preds[i])) if preds[i] else 0.0)
        for k, i in enumerate(ids):
            base = (sum(ys.get(p, 0.0) for p in preds[i]) / len(preds[i])
                    if preds[i] else 0.0)
            y = base
            taken = [ys[j] for j in ids[:k]]
            while any(abs(y - t) < 150 for t in taken):
                y += 150
            ys[i] = y
    for i, node in enumerate(res.nodes):
        node.layer = layer[i]
        node.x = layer[i] * 270.0
        node.y = ys.get(i, 0.0)


# --------------------------------------------------------------------------- #
NODE_W = 232


class InfoNodeItem(QGraphicsItem):
    H = 84

    def __init__(self, t: TNode):
        super().__init__()
        self.t = t
        self.setPos(t.x, t.y)
        self.setFlag(QGraphicsItem.ItemIsSelectable)
        self.setZValue(1)

    def boundingRect(self) -> QRectF:
        return QRectF(-2, -2, NODE_W + 4, self.H + 4)

    def out_pos(self) -> QPointF:
        return self.mapToScene(QPointF(NODE_W, self.H / 2))

    def in_pos(self) -> QPointF:
        return self.mapToScene(QPointF(0, self.H / 2))

    def paint(self, p: QPainter, opt, widget=None):
        p.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(0, 0, NODE_W, self.H)
        path = QPainterPath()
        path.addRoundedRect(rect, 7, 7)
        p.fillPath(path, QColor("#2f3037") if self.isSelected()
                   else QColor("#26272d"))
        p.setPen(QPen(QColor("#4f8cff") if self.isSelected()
                      else QColor("#3a3b42"), 1.4))
        p.drawPath(path)

        head = QPainterPath()
        head.addRoundedRect(QRectF(0, 0, NODE_W, 24), 7, 7)
        head.addRect(QRectF(0, 16, NODE_W, 8))
        p.fillPath(head.simplified(), QColor(self.t.color).darker(115))
        p.setPen(QPen(QColor("#0e0f12")))
        f = QFont()
        f.setBold(True)
        f.setPointSizeF(9.3)
        p.setFont(f)
        p.drawText(QRectF(10, 0, NODE_W - 20, 24),
                   Qt.AlignVCenter | Qt.AlignLeft, self.t.title)

        f2 = QFont()
        f2.setPointSizeF(8.0)
        p.setFont(f2)
        p.setPen(QPen(QColor("#9aa0ab")))
        p.drawText(QRectF(12, 28, NODE_W - 24, 15),
                   Qt.AlignVCenter | Qt.AlignLeft, self.t.detail[:46])
        if self.t.params:
            p.drawText(QRectF(12, 43, NODE_W - 24, 15),
                       Qt.AlignVCenter | Qt.AlignLeft,
                       f"params: {self.t.params:,}")

        mono = QFont("monospace")
        mono.setPointSizeF(8.4)
        p.setFont(mono)
        p.setPen(QPen(QColor("#2dd4bf")))
        p.drawText(QRectF(12, self.H - 20, NODE_W - 24, 16),
                   Qt.AlignVCenter | Qt.AlignLeft, self.t.shape)
        self.setToolTip(f"{self.t.title}\n{self.t.detail}\n→ {self.t.shape}")


# --------------------------------------------------------------------------- #
class InspectorTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        split = QSplitter(Qt.Horizontal)
        outer.addWidget(split)

        # ------------------------------------------------- left: inputs
        left = QWidget()
        ll = QVBoxLayout(left)
        title = QLabel("Inspect an existing model")
        title.setObjectName("panelTitle")
        ll.addWidget(title)

        form = QFormLayout()
        wd_row = QWidget()
        wl = QHBoxLayout(wd_row)
        wl.setContentsMargins(0, 0, 0, 0)
        self.workdir = QLineEdit()
        self.workdir.setPlaceholderText("folder containing your model code")
        b = QPushButton("Browse…")
        b.clicked.connect(self._pick_dir)
        wl.addWidget(self.workdir, 1)
        wl.addWidget(b)
        form.addRow("working dir", wd_row)
        self.shape_edit = QLineEdit("1, 1, 256, 256")
        self.shape_edit.setToolTip(
            "Full input tensor shape including batch, e.g. 1, 3, 224, 224")
        form.addRow("input shape", self.shape_edit)
        ll.addLayout(form)

        ll.addWidget(QLabel("Python code that loads the model "
                            "(must define `model`):"))
        self.code = QPlainTextEdit(DEFAULT_CODE)
        mono = QFont("monospace")
        mono.setStyleHint(QFont.Monospace)
        self.code.setFont(mono)
        self.code.setTabStopDistance(28)
        ll.addWidget(self.code, 1)

        warn = QLabel("⚠ The snippet is executed as regular Python on this "
                      "machine - only run code you trust.")
        warn.setObjectName("hint")
        warn.setWordWrap(True)
        ll.addWidget(warn)

        run = QPushButton("Load && visualize model")
        run.setObjectName("primary")
        run.clicked.connect(self.run_trace)
        ll.addWidget(run)
        self.status = QLabel("")
        self.status.setObjectName("hint")
        self.status.setWordWrap(True)
        ll.addWidget(self.status)
        split.addWidget(left)

        # ------------------------------------------------- right: view + table
        right = QSplitter(Qt.Vertical)
        self.scene = QGraphicsScene()
        self.scene.setSceneRect(-2000, -3000, 30000, 9000)
        self.view = GraphView(self.scene, read_only=True)
        right.addWidget(self.view)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["#", "layer", "output shape",
                                              "params"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._select_from_table)
        right.addWidget(self.table)
        right.setSizes([520, 240])
        split.addWidget(right)
        split.setSizes([430, 900])
        self._items: List[InfoNodeItem] = []

    # ----------------------------------------------------------------- actions
    def _pick_dir(self):
        p = QFileDialog.getExistingDirectory(self, "Working directory")
        if p:
            self.workdir.setText(p)

    def run_trace(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            QMessageBox.critical(
                self, "PyTorch not installed",
                "The Model Inspector needs PyTorch.\n\n"
                "Install it with:  pip install torch")
            return

        shape_txt = self.shape_edit.text().strip()
        try:
            shape = tuple(int(v) for v in shape_txt.replace("×", ",")
                          .replace(" ", "").split(",") if v)
            if len(shape) < 2:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "Bad input shape",
                                "Enter the full tensor shape incl. batch, "
                                "e.g.  1, 3, 224, 224")
            return

        wd = self.workdir.text().strip()
        old_cwd = os.getcwd()
        added = False
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if wd:
                if not os.path.isdir(wd):
                    raise RuntimeError("Working directory does not exist: "
                                       + wd)
                sys.path.insert(0, wd)
                added = True
                os.chdir(wd)
            import torch
            ns = {"torch": torch, "__name__": "__mms_inspect__"}
            exec(compile(self.code.toPlainText(), "<model snippet>", "exec"),
                 ns)
            model = ns.get("model")
            if model is None:
                cands = [v for v in ns.values()
                         if isinstance(v, torch.nn.Module)]
                if len(cands) == 1:
                    model = cands[0]
            if model is None or not isinstance(model, torch.nn.Module):
                raise RuntimeError("The snippet must leave an nn.Module in a "
                                   "variable named `model`.")
            res = trace_model(model, shape)
        except Exception:
            QApplication.restoreOverrideCursor()
            tb = traceback.format_exc(limit=8)
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Critical)
            box.setWindowTitle("Could not load / trace model")
            box.setText("Loading or tracing the model failed.")
            box.setDetailedText(tb)
            box.exec()
            self.status.setText("✗ failed - see error details")
            return
        finally:
            if added:
                try:
                    sys.path.remove(wd)
                except ValueError:
                    pass
            os.chdir(old_cwd)
            QApplication.restoreOverrideCursor()

        self._show(res)

    # ----------------------------------------------------------------- display
    def _show(self, res: TraceResult):
        self.scene.clear()
        self._items = []
        pos: Dict[int, InfoNodeItem] = {}
        for t in res.nodes:
            it = InfoNodeItem(t)
            self.scene.addItem(it)
            pos[t.id] = it
            self._items.append(it)
        for a, b in res.edges:
            if a in pos and b in pos:
                e = QGraphicsPathItem(bezier_path(pos[a].out_pos(),
                                                  pos[b].in_pos()))
                e.setPen(QPen(QColor("#8b93a3"), 2))
                e.setZValue(0)
                self.scene.addItem(e)
        self.view.fit_all()

        self.table.setRowCount(len(res.nodes))
        for r, t in enumerate(res.nodes):
            self.table.setItem(r, 0, QTableWidgetItem(str(r + 1)))
            self.table.setItem(r, 1, QTableWidgetItem(
                t.title + ("  ·  " + t.detail if t.detail else "")))
            sh = QTableWidgetItem(t.shape)
            sh.setForeground(QBrush(QColor("#2dd4bf")))
            self.table.setItem(r, 2, sh)
            pc = QTableWidgetItem(f"{t.params:,}" if t.params else "–")
            pc.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(r, 3, pc)
        self.status.setText(
            f"✓ traced with {res.method}  ·  {len(res.nodes)} nodes  ·  "
            f"{res.total_params:,} trainable parameters")

    def _select_from_table(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        r = rows[0].row()
        if 0 <= r < len(self._items):
            self.scene.clearSelection()
            it = self._items[r]
            it.setSelected(True)
            self.view.ensureVisible(it, 100, 100)
