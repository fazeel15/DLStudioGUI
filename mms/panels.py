"""Dock panels: layer palette (drag source), node properties editor,
and the tensor-flow table with a step-by-step "simulate" animation.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QByteArray, QMimeData, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QDrag
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox,
                               QDoubleSpinBox, QFormLayout, QHeaderView,
                               QLabel, QLineEdit, QSpinBox, QTableWidget,
                               QTableWidgetItem, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from . import registry
from .editor import MIME_LAYER, GraphScene
from .graph import shape_str


# --------------------------------------------------------------------------- #
class PaletteTree(QTreeWidget):
    """Searchable, draggable list of all available layers grouped by category."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderHidden(True)
        self.setDragEnabled(True)
        self.setIndentation(12)
        self.populate()

    def populate(self, query: str = ""):
        self.clear()
        q = query.lower().strip()
        for cat, defs in registry.layers_by_category().items():
            matches = [d for d in defs
                       if not q or q in d.title.lower() or q in d.key.lower()
                       or q in cat.lower()]
            if not matches:
                continue
            top = QTreeWidgetItem([cat])
            top.setFlags(Qt.ItemIsEnabled)
            color = QColor(registry.CATEGORY_COLORS.get(cat, "#4f8cff"))
            top.setForeground(0, QBrush(color))
            f = top.font(0)
            f.setBold(True)
            top.setFont(0, f)
            self.addTopLevelItem(top)
            for d in matches:
                child = QTreeWidgetItem([d.title])
                child.setData(0, Qt.UserRole, d.key)
                child.setToolTip(0, d.help or d.title)
                top.addChild(child)
            top.setExpanded(bool(q) or cat in ("Input / Output", "Convolution",
                                               "Blocks", "Task Heads"))

    def startDrag(self, actions):
        item = self.currentItem()
        if not item:
            return
        key = item.data(0, Qt.UserRole)
        if not key:
            return
        mime = QMimeData()
        mime.setData(MIME_LAYER, QByteArray(key.encode("utf-8")))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.CopyAction)


class PalettePanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search layers…  (drag onto canvas)")
        self.search.setClearButtonEnabled(True)
        self.tree = PaletteTree()
        self.search.textChanged.connect(self.tree.populate)
        lay.addWidget(self.search)
        lay.addWidget(self.tree)
        hint = QLabel("Double-click also adds at canvas centre.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        lay.addWidget(hint)


# --------------------------------------------------------------------------- #
class PropertiesPanel(QWidget):
    """Typed parameter editors for the currently selected node."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene: Optional[GraphScene] = None
        self.node_id: Optional[int] = None
        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(8, 8, 8, 8)
        self.title = QLabel("Properties")
        self.title.setObjectName("panelTitle")
        self._outer.addWidget(self.title)
        self.form_holder = QWidget()
        self.form = QFormLayout(self.form_holder)
        self.form.setLabelAlignment(Qt.AlignRight)
        self._outer.addWidget(self.form_holder)
        self.help = QLabel("")
        self.help.setObjectName("hint")
        self.help.setWordWrap(True)
        self._outer.addWidget(self.help)
        self._outer.addStretch(1)
        self.set_node(None, None)

    def set_node(self, scene: Optional[GraphScene], node_id: Optional[int]):
        self.scene = scene
        self.node_id = node_id
        while self.form.rowCount():
            self.form.removeRow(0)
        if scene is None or node_id is None or node_id not in scene.graph.nodes:
            self.title.setText("Properties")
            self.help.setText("Select a single node to edit its parameters.")
            return
        node = scene.graph.nodes[node_id]
        ldef = node.ldef
        self.title.setText(f"{ldef.title}   ·   #{node.id}")
        self.help.setText(ldef.help)

        name_edit = QLineEdit(node.name)
        name_edit.setPlaceholderText(ldef.title)
        name_edit.editingFinished.connect(
            lambda w=name_edit: self._set_name(w.text()))
        self.form.addRow("label", name_edit)

        for pdef in ldef.params:
            w = self._editor_for(node, pdef)
            w.setToolTip(pdef.help)
            self.form.addRow(pdef.name, w)

    # ------------------------------------------------------------- editors
    def _editor_for(self, node, pdef: registry.ParamDef) -> QWidget:
        val = node.params.get(pdef.name, pdef.default)
        if pdef.ptype == "int":
            w = QSpinBox()
            w.setRange(int(pdef.minimum if pdef.minimum is not None else -10**6),
                       int(pdef.maximum if pdef.maximum is not None else 10**6))
            try:
                w.setValue(int(val))
            except (TypeError, ValueError):
                w.setValue(int(pdef.default))
            w.valueChanged.connect(
                lambda v, n=pdef.name: self._apply(n, int(v)))
            return w
        if pdef.ptype == "float":
            w = QDoubleSpinBox()
            w.setDecimals(4)
            w.setSingleStep(pdef.step or 0.1)
            w.setRange(pdef.minimum if pdef.minimum is not None else -1e9,
                       pdef.maximum if pdef.maximum is not None else 1e9)
            try:
                w.setValue(float(val))
            except (TypeError, ValueError):
                w.setValue(float(pdef.default))
            w.valueChanged.connect(
                lambda v, n=pdef.name: self._apply(n, float(v)))
            return w
        if pdef.ptype == "bool":
            w = QCheckBox()
            w.setChecked(bool(val))
            w.toggled.connect(lambda v, n=pdef.name: self._apply(n, bool(v)))
            return w
        if pdef.ptype == "choice":
            w = QComboBox()
            w.addItems(pdef.choices or [])
            idx = w.findText(str(val))
            w.setCurrentIndex(idx if idx >= 0 else 0)
            w.currentTextChanged.connect(
                lambda v, n=pdef.name: self._apply(n, v))
            return w
        w = QLineEdit(str(val))
        w.editingFinished.connect(
            lambda wid=w, n=pdef.name: self._apply(n, wid.text()))
        return w

    def _apply(self, name: str, value):
        if self.scene is None or self.node_id is None:
            return
        before = self.scene.graph.nodes[self.node_id].input_count()
        self.scene.graph.set_param(self.node_id, name, value)
        after = self.scene.graph.nodes[self.node_id].input_count()
        self.scene.recompute()
        if before != after:                       # sockets changed -> rebuild row
            self.set_node(self.scene, self.node_id)

    def _set_name(self, text: str):
        if self.scene is None or self.node_id is None:
            return
        self.scene.graph.nodes[self.node_id].name = text.strip()
        self.scene.recompute()


# --------------------------------------------------------------------------- #
class ShapeFlowTable(QWidget):
    """Execution-order table of layers with their output shapes & param counts,
    plus a play-through animation highlighting the tensor flow."""

    row_selected = Signal(int)   # node id

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene: Optional[GraphScene] = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.caption = QLabel("Tensor flow")
        self.caption.setObjectName("panelTitle")
        lay.addWidget(self.caption)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["#", "layer", "output shape",
                                              "params"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._emit_selection)
        lay.addWidget(self.table)
        self.total = QLabel("")
        self.total.setObjectName("hint")
        lay.addWidget(self.total)
        self._timer = QTimer(self)
        self._timer.setInterval(280)
        self._timer.timeout.connect(self._step_anim)
        self._anim_row = -1
        self._row_node: list[int] = []

    def attach(self, scene: GraphScene):
        self.scene = scene
        scene.graph_changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        if not self.scene:
            return
        self.stop_animation()
        g = self.scene.graph
        rows = g.execution_rows()
        self._row_node = [n.id for n in rows]
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for r, node in enumerate(rows):
            self.table.setItem(r, 0, QTableWidgetItem(str(r + 1)))
            self.table.setItem(r, 1, QTableWidgetItem(node.display_name()))
            shape_item = QTableWidgetItem(shape_str(node))
            if node.error:
                shape_item.setForeground(QBrush(QColor("#f87171")))
                shape_item.setToolTip(node.error)
            else:
                shape_item.setForeground(QBrush(QColor("#2dd4bf")))
            self.table.setItem(r, 2, shape_item)
            pc = QTableWidgetItem(f"{node.param_count:,}"
                                  if node.param_count else "–")
            pc.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(r, 3, pc)
        self.table.blockSignals(False)
        self.total.setText(f"Total trainable parameters: {g.total_params():,}")

    def _emit_selection(self):
        rows = self.table.selectionModel().selectedRows()
        if rows and 0 <= rows[0].row() < len(self._row_node):
            self.row_selected.emit(self._row_node[rows[0].row()])

    def highlight_node(self, node_id: int):
        if node_id in self._row_node:
            r = self._row_node.index(node_id)
            self.table.blockSignals(True)
            self.table.selectRow(r)
            self.table.blockSignals(False)

    # ------------------------------------------------------------- animation
    def start_animation(self):
        if not self._row_node:
            return
        self._anim_row = -1
        self._timer.start()

    def stop_animation(self):
        self._timer.stop()
        self._anim_row = -1

    def _step_anim(self):
        self._anim_row += 1
        if self._anim_row >= len(self._row_node):
            self.stop_animation()
            return
        nid = self._row_node[self._anim_row]
        self.table.selectRow(self._anim_row)
        if self.scene:
            self.scene.select_node(nid)
            for v in self.scene.views():
                item = self.scene.node_items.get(nid)
                if item:
                    v.ensureVisible(item, 80, 80)
