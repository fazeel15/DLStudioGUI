"""Node-graph canvas: QGraphicsScene/View with draggable layer nodes,
bezier edges, socket drag-to-connect, pan/zoom and palette drag-drop.
"""

from __future__ import annotations

from typing import Dict, Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QPainter, QPainterPath,
                           QPen, QPolygonF)
from PySide6.QtWidgets import (QGraphicsItem, QGraphicsPathItem,
                               QGraphicsScene, QGraphicsView, QMenu)

from . import registry
from .graph import Edge, Graph

MIME_LAYER = "application/x-mms-layer"

NODE_W = 216
HEADER_H = 26
ROW_H = 16
SOCKET_R = 6.0
SOCKET_GAP = 20

COL_BG = QColor("#26272d")
COL_BG_SEL = QColor("#2f3037")
COL_BORDER = QColor("#3a3b42")
COL_BORDER_SEL = QColor("#4f8cff")
COL_TEXT = QColor("#e7e9ee")
COL_SUB = QColor("#9aa0ab")
COL_SHAPE = QColor("#2dd4bf")
COL_ERR = QColor("#f87171")
COL_EDGE = QColor("#8b93a3")
COL_EDGE_SEL = QColor("#4f8cff")
COL_SOCKET = QColor("#aab2c0")
COL_SOCKET_IN = QColor("#4f8cff")


def _cat_color(key: str) -> QColor:
    ldef = registry.get(key)
    return QColor(registry.CATEGORY_COLORS.get(ldef.category, "#4f8cff"))


# --------------------------------------------------------------------------- #
class SocketItem(QGraphicsItem):
    """Small circle; is_input distinguishes left (inputs) vs right (output)."""

    def __init__(self, parent: "NodeItem", index: int, is_input: bool):
        super().__init__(parent)
        self.node_item = parent
        self.index = index
        self.is_input = is_input
        self.setAcceptHoverEvents(True)
        self._hover = False

    def boundingRect(self) -> QRectF:
        r = SOCKET_R + 3
        return QRectF(-r, -r, 2 * r, 2 * r)

    def paint(self, p: QPainter, opt, widget=None):
        p.setRenderHint(QPainter.Antialiasing)
        col = COL_SOCKET_IN if self.is_input else COL_SHAPE
        if self._hover:
            p.setBrush(QBrush(col.lighter(140)))
        else:
            p.setBrush(QBrush(col))
        p.setPen(QPen(QColor("#15161a"), 1.2))
        r = SOCKET_R + (1.5 if self._hover else 0)
        p.drawEllipse(QPointF(0, 0), r, r)

    def hoverEnterEvent(self, e):
        self._hover = True
        self.update()

    def hoverLeaveEvent(self, e):
        self._hover = False
        self.update()

    def scene_pos(self) -> QPointF:
        return self.mapToScene(QPointF(0, 0))


# --------------------------------------------------------------------------- #
class NodeItem(QGraphicsItem):
    def __init__(self, scene: "GraphScene", node_id: int):
        super().__init__()
        self.gscene = scene
        self.node_id = node_id
        self.setFlags(QGraphicsItem.ItemIsMovable |
                      QGraphicsItem.ItemIsSelectable |
                      QGraphicsItem.ItemSendsGeometryChanges)
        self.setZValue(1)
        self.in_sockets: list[SocketItem] = []
        self.out_socket: Optional[SocketItem] = None
        self._height = 80.0
        self.rebuild_sockets()

    # ------------------------------------------------------------- data access
    @property
    def node(self):
        return self.gscene.graph.nodes.get(self.node_id)

    def rebuild_sockets(self):
        for s in self.in_sockets:
            s.setParentItem(None)
            if s.scene():
                s.scene().removeItem(s)
        self.in_sockets = []
        node = self.node
        if node is None:
            return
        n_in = node.input_count()
        self.refresh_geometry()
        top = HEADER_H + 14
        for i in range(n_in):
            s = SocketItem(self, i, True)
            s.setPos(0, top + i * SOCKET_GAP)
            self.in_sockets.append(s)
        if self.out_socket is None:
            self.out_socket = SocketItem(self, 0, False)
        self.out_socket.setPos(NODE_W, self._height / 2)

    def refresh_geometry(self):
        node = self.node
        if node is None:
            return
        summary = node.ldef.summary(node.params)
        n_rows = min(3, len(summary)) + 1            # + shape row
        n_in = node.input_count()
        body = max(n_rows * ROW_H + 18, n_in * SOCKET_GAP + 16, 44)
        self.prepareGeometryChange()
        self._height = HEADER_H + body
        if self.out_socket:
            self.out_socket.setPos(NODE_W, self._height / 2)

    def boundingRect(self) -> QRectF:
        return QRectF(-2, -2, NODE_W + 4, self._height + 4)

    def paint(self, p: QPainter, opt, widget=None):
        node = self.node
        if node is None:
            return
        p.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(0, 0, NODE_W, self._height)
        path = QPainterPath()
        path.addRoundedRect(rect, 7, 7)
        p.fillPath(path, COL_BG_SEL if self.isSelected() else COL_BG)
        pen = QPen(COL_BORDER_SEL if self.isSelected() else COL_BORDER,
                   1.6 if self.isSelected() else 1.2)
        if node.error:
            pen = QPen(COL_ERR, 1.6)
        p.setPen(pen)
        p.drawPath(path)

        # header strip in category colour
        hpath = QPainterPath()
        hpath.addRoundedRect(QRectF(0, 0, NODE_W, HEADER_H), 7, 7)
        hpath.addRect(QRectF(0, HEADER_H - 8, NODE_W, 8))
        p.fillPath(hpath.simplified(), _cat_color(node.key).darker(115))
        p.setPen(QPen(QColor("#0e0f12")))
        f = QFont()
        f.setPointSizeF(9.5)
        f.setBold(True)
        p.setFont(f)
        p.drawText(QRectF(10, 0, NODE_W - 20, HEADER_H),
                   Qt.AlignVCenter | Qt.AlignLeft, node.display_name())

        # parameter summary lines
        f2 = QFont()
        f2.setPointSizeF(8.2)
        p.setFont(f2)
        p.setPen(QPen(COL_SUB))
        y = HEADER_H + 4
        for line in node.ldef.summary(node.params)[:3]:
            p.drawText(QRectF(12, y, NODE_W - 24, ROW_H),
                       Qt.AlignVCenter | Qt.AlignLeft, line)
            y += ROW_H

        # shape / error line
        from .graph import shape_str
        txt = shape_str(node)
        p.setPen(QPen(COL_ERR if node.error else COL_SHAPE))
        f3 = QFont("monospace")
        f3.setPointSizeF(8.4)
        p.setFont(f3)
        p.drawText(QRectF(12, self._height - ROW_H - 4, NODE_W - 24, ROW_H),
                   Qt.AlignVCenter | Qt.AlignLeft, txt)
        self.setToolTip(node.error or node.ldef.help or node.ldef.title)

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            node = self.node
            if node is not None:
                node.x, node.y = self.pos().x(), self.pos().y()
            self.gscene.update_edges_for(self.node_id)
        return super().itemChange(change, value)

    def socket_at(self, scene_pos: QPointF) -> Optional[SocketItem]:
        for s in self.in_sockets + ([self.out_socket] if self.out_socket else []):
            if (s.scene_pos() - scene_pos).manhattanLength() < 14:
                return s
        return None


# --------------------------------------------------------------------------- #
class EdgeItem(QGraphicsPathItem):
    def __init__(self, scene: "GraphScene", edge: Edge):
        super().__init__()
        self.gscene = scene
        self.edge = edge
        self.setZValue(0)
        self.setFlags(QGraphicsItem.ItemIsSelectable)
        self.setPen(QPen(COL_EDGE, 2.0))
        self.refresh()

    def refresh(self):
        src_item = self.gscene.node_items.get(self.edge.src)
        dst_item = self.gscene.node_items.get(self.edge.dst)
        if not src_item or not dst_item:
            return
        if self.edge.dst_socket >= len(dst_item.in_sockets):
            return
        p1 = src_item.out_socket.scene_pos()
        p2 = dst_item.in_sockets[self.edge.dst_socket].scene_pos()
        self.setPath(bezier_path(p1, p2))

    def paint(self, p, opt, widget=None):
        pen = QPen(COL_EDGE_SEL if self.isSelected() else COL_EDGE,
                   2.6 if self.isSelected() else 2.0)
        self.setPen(pen)
        super().paint(p, opt, widget)


def bezier_path(p1: QPointF, p2: QPointF) -> QPainterPath:
    path = QPainterPath(p1)
    dx = max(40.0, abs(p2.x() - p1.x()) * 0.5)
    path.cubicTo(QPointF(p1.x() + dx, p1.y()),
                 QPointF(p2.x() - dx, p2.y()), p2)
    return path


# --------------------------------------------------------------------------- #
class GraphScene(QGraphicsScene):
    graph_changed = Signal()          # structure/params changed -> recompute done
    selection_changed_node = Signal(object)   # node_id or None

    def __init__(self, graph: Graph, parent=None):
        super().__init__(parent)
        self.graph = graph
        self.node_items: Dict[int, NodeItem] = {}
        self.edge_items: Dict[Edge, EdgeItem] = {}
        self.setSceneRect(-4000, -4000, 8000, 8000)
        self._temp_edge: Optional[QGraphicsPathItem] = None
        self._drag_from: Optional[SocketItem] = None
        self.selectionChanged.connect(self._on_selection)

    # ------------------------------------------------------------- building
    def rebuild_from_graph(self):
        for it in list(self.edge_items.values()):
            self.removeItem(it)
        for it in list(self.node_items.values()):
            self.removeItem(it)
        self.node_items.clear()
        self.edge_items.clear()
        for nid, node in self.graph.nodes.items():
            item = NodeItem(self, nid)
            item.setPos(node.x, node.y)
            self.addItem(item)
            self.node_items[nid] = item
        for e in self.graph.edges:
            ei = EdgeItem(self, e)
            self.addItem(ei)
            self.edge_items[e] = ei
        self.recompute()

    def recompute(self):
        self.graph.recompute()
        for nid, item in self.node_items.items():
            n_sock = len(item.in_sockets)
            node = item.node
            if node and node.input_count() != n_sock:
                item.rebuild_sockets()
            item.refresh_geometry()
            item.update()
        self.sync_edges()
        self.graph_changed.emit()

    def sync_edges(self):
        current = set(self.graph.edges)
        for e in list(self.edge_items):
            if e not in current:
                self.removeItem(self.edge_items.pop(e))
        for e in current:
            if e not in self.edge_items:
                ei = EdgeItem(self, e)
                self.addItem(ei)
                self.edge_items[e] = ei
        for ei in self.edge_items.values():
            ei.refresh()

    def update_edges_for(self, node_id: int):
        for e, ei in self.edge_items.items():
            if e.src == node_id or e.dst == node_id:
                ei.refresh()

    # ------------------------------------------------------------- node ops
    def add_node(self, key: str, pos: QPointF):
        node = self.graph.add_node(key, pos.x(), pos.y())
        item = NodeItem(self, node.id)
        item.setPos(node.x, node.y)
        self.addItem(item)
        self.node_items[node.id] = item
        self.recompute()
        self.clearSelection()
        item.setSelected(True)
        return node

    def delete_selection(self):
        edges = [it.edge for it in self.selectedItems() if isinstance(it, EdgeItem)]
        nodes = [it.node_id for it in self.selectedItems() if isinstance(it, NodeItem)]
        for e in edges:
            if e in self.graph.edges:
                self.graph.disconnect(e)
        for nid in nodes:
            if nid in self.graph.nodes:
                self.graph.remove_node(nid)
                item = self.node_items.pop(nid, None)
                if item:
                    self.removeItem(item)
        self.recompute()

    def duplicate_selection(self):
        new_ids = []
        for it in self.selectedItems():
            if isinstance(it, NodeItem) and it.node:
                src = it.node
                node = self.graph.add_node(src.key, src.x + 40, src.y + 40,
                                           params=dict(src.params))
                item = NodeItem(self, node.id)
                item.setPos(node.x, node.y)
                self.addItem(item)
                self.node_items[node.id] = item
                new_ids.append(node.id)
        if new_ids:
            self.clearSelection()
            for nid in new_ids:
                self.node_items[nid].setSelected(True)
            self.recompute()

    # ------------------------------------------------------------- selection
    def _on_selection(self):
        sel = [it for it in self.selectedItems() if isinstance(it, NodeItem)]
        self.selection_changed_node.emit(sel[0].node_id if len(sel) == 1 else None)

    def select_node(self, node_id: int):
        self.blockSignals(True)
        self.clearSelection()
        self.blockSignals(False)
        item = self.node_items.get(node_id)
        if item:
            item.setSelected(True)

    # ------------------------------------------------------------- edge drag
    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            it = self.itemAt(ev.scenePos(), self.views()[0].transform()
                             if self.views() else None)
            if isinstance(it, SocketItem):
                self._drag_from = it
                self._temp_edge = QGraphicsPathItem()
                self._temp_edge.setPen(QPen(COL_EDGE_SEL, 2, Qt.DashLine))
                self._temp_edge.setZValue(5)
                self.addItem(self._temp_edge)
                ev.accept()
                return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._temp_edge and self._drag_from:
            p1 = self._drag_from.scene_pos()
            p2 = ev.scenePos()
            if self._drag_from.is_input:
                p1, p2 = p2, p1
            self._temp_edge.setPath(bezier_path(p1, p2))
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._temp_edge and self._drag_from:
            self.removeItem(self._temp_edge)
            self._temp_edge = None
            start = self._drag_from
            self._drag_from = None
            target: Optional[SocketItem] = None
            for item in self.items(ev.scenePos()):
                if isinstance(item, SocketItem):
                    target = item
                    break
                if isinstance(item, NodeItem):
                    target = item.socket_at(ev.scenePos())
                    if target:
                        break
            if target and target is not start:
                self._try_connect(start, target)
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def _try_connect(self, a: SocketItem, b: SocketItem):
        if a.is_input == b.is_input:
            self._flash_status("Connect an output (right) to an input (left).")
            return
        out_s, in_s = (b, a) if a.is_input else (a, b)
        src = out_s.node_item.node_id
        dst = in_s.node_item.node_id
        ok, msg = self.graph.connect(src, dst, in_s.index)
        if not ok:
            self._flash_status(msg)
            return
        self.recompute()

    def _flash_status(self, msg: str):
        for v in self.views():
            w = v.window()
            if hasattr(w, "statusBar"):
                w.statusBar().showMessage("⚠ " + msg, 4000)

    # ------------------------------------------------------------- drag-drop
    def dragEnterEvent(self, ev):
        if ev.mimeData().hasFormat(MIME_LAYER):
            ev.acceptProposedAction()
        else:
            super().dragEnterEvent(ev)

    def dragMoveEvent(self, ev):
        if ev.mimeData().hasFormat(MIME_LAYER):
            ev.acceptProposedAction()
        else:
            super().dragMoveEvent(ev)

    def dropEvent(self, ev):
        if ev.mimeData().hasFormat(MIME_LAYER):
            key = bytes(ev.mimeData().data(MIME_LAYER)).decode("utf-8")
            self.add_node(key, ev.scenePos())
            ev.acceptProposedAction()
        else:
            super().dropEvent(ev)

    # ------------------------------------------------------------- context menu
    def contextMenuEvent(self, ev):
        item = self.itemAt(ev.scenePos(), self.views()[0].transform()
                           if self.views() else None)
        menu = QMenu()
        if isinstance(item, (NodeItem, SocketItem)) or isinstance(item, EdgeItem):
            if isinstance(item, SocketItem):
                item = item.node_item
            if not item.isSelected():
                self.clearSelection()
                item.setSelected(True)
            menu.addAction("Duplicate (Ctrl+D)", self.duplicate_selection)
            menu.addAction("Delete (Del)", self.delete_selection)
        else:
            add = menu.addMenu("Add layer")
            for cat, defs in registry.layers_by_category().items():
                sub = add.addMenu(cat)
                for ld in defs:
                    sub.addAction(
                        ld.title,
                        lambda k=ld.key, p=ev.scenePos(): self.add_node(k, p))
        menu.exec(ev.screenPos())


# --------------------------------------------------------------------------- #
class GraphView(QGraphicsView):
    def __init__(self, scene: GraphScene, parent=None, read_only=False):
        super().__init__(scene, parent)
        self.read_only = read_only
        self.setRenderHints(QPainter.Antialiasing |
                            QPainter.SmoothPixmapTransform |
                            QPainter.TextAntialiasing)
        self.setDragMode(QGraphicsView.RubberBandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setViewportUpdateMode(QGraphicsView.BoundingRectViewportUpdate)
        self.setAcceptDrops(not read_only)
        self.setBackgroundBrush(QBrush(QColor("#1e1f24")))
        self._panning = False
        self._pan_start = QPointF()

    def drawBackground(self, painter: QPainter, rect: QRectF):
        super().drawBackground(painter, rect)
        grid = 28
        pen = QPen(QColor("#24252b"), 1)
        painter.setPen(pen)
        left = int(rect.left()) - int(rect.left()) % grid
        top = int(rect.top()) - int(rect.top()) % grid
        x = left
        while x < rect.right():
            painter.drawLine(int(x), int(rect.top()), int(x), int(rect.bottom()))
            x += grid
        y = top
        while y < rect.bottom():
            painter.drawLine(int(rect.left()), int(y), int(rect.right()), int(y))
            y += grid

    def wheelEvent(self, ev):
        factor = 1.15 if ev.angleDelta().y() > 0 else 1 / 1.15
        cur = self.transform().m11()
        if 0.12 < cur * factor < 4.0:
            self.scale(factor, factor)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.MiddleButton:
            self._panning = True
            self._pan_start = ev.position()
            self.setCursor(Qt.ClosedHandCursor)
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._panning:
            d = ev.position() - self._pan_start
            self._pan_start = ev.position()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - int(d.x()))
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - int(d.y()))
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.MiddleButton and self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            ev.accept()
            return
        super().mouseReleaseEvent(ev)

    def keyPressEvent(self, ev):
        sc: GraphScene = self.scene()
        if self.read_only:
            super().keyPressEvent(ev)
            return
        if ev.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            sc.delete_selection()
            ev.accept()
            return
        if ev.key() == Qt.Key_D and ev.modifiers() & Qt.ControlModifier:
            sc.duplicate_selection()
            ev.accept()
            return
        if ev.key() == Qt.Key_F:
            self.fit_all()
            ev.accept()
            return
        super().keyPressEvent(ev)

    def fit_all(self):
        items = self.scene().itemsBoundingRect()
        if not items.isNull():
            self.fitInView(items.adjusted(-60, -60, 60, 60), Qt.KeepAspectRatio)
