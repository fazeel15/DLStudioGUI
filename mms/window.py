"""Main application window for Medical Model Studio."""
from __future__ import annotations

import os
import traceback

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QDockWidget, QFileDialog, QMainWindow, QMenu, QMessageBox, QTabWidget,
    QToolBar, QToolButton, QWidget, QVBoxLayout, QLabel,
)

from . import registry, templates
from .codegen_model import CodegenError, generate_model_source
from .editor import GraphScene, GraphView
from .exporter import ExportDialog
from .graph import Graph
from .inspector import InspectorTab
from .panels import PalettePanel, PropertiesPanel, ShapeFlowTable


class BuilderTab(QWidget):
    """Container widget for the node editor (docks live on the main window)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = GraphScene(Graph())
        self.view = GraphView(self.scene)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.view)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Medical Model Studio — PyTorch model designer")
        self.resize(1480, 900)

        self._current_path: str | None = None

        # ------------------------------------------------------------ tabs
        self.tabs = QTabWidget()
        self.builder = BuilderTab()
        self.inspector = InspectorTab()
        self.tabs.addTab(self.builder, "Model Builder")
        self.tabs.addTab(self.inspector, "Model Inspector")
        self.setCentralWidget(self.tabs)

        self.scene = self.builder.scene
        self.view = self.builder.view

        # ------------------------------------------------------------ docks
        self.palette_panel = PalettePanel()
        self.palette_dock = self._dock("Layer palette", self.palette_panel,
                                       Qt.LeftDockWidgetArea)

        self.props = PropertiesPanel()
        self.props_dock = self._dock("Properties", self.props,
                                     Qt.RightDockWidgetArea)

        self.flow = ShapeFlowTable()
        self.flow.attach(self.scene)
        self.flow_dock = self._dock("Tensor shape flow", self.flow,
                                    Qt.RightDockWidgetArea)
        self.splitDockWidget(self.props_dock, self.flow_dock, Qt.Vertical)

        # ------------------------------------------------------------ wiring
        self.scene.selection_changed_node.connect(self._on_node_selected)
        self.flow.row_selected.connect(self._on_table_row)
        self.palette_panel.tree.itemDoubleClicked.connect(self._palette_double)
        self.scene.graph_changed.connect(self._update_status)
        self.tabs.currentChanged.connect(self._on_tab_changed)

        # ------------------------------------------------------------ toolbar
        self._build_toolbar()
        self.statusBar().showMessage("Drop layers from the palette, or load a "
                                     "template to get going.")
        self._update_status()

    # ----------------------------------------------------------------- UI
    def _dock(self, title: str, widget: QWidget, area) -> QDockWidget:
        d = QDockWidget(title, self)
        d.setObjectName(title.replace(" ", "_"))
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetMovable |
                      QDockWidget.DockWidgetFloatable)
        self.addDockWidget(area, d)
        return d

    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setObjectName("main_toolbar")
        tb.setMovable(False)
        self.addToolBar(tb)

        def act(text, slot, shortcut=None, tip=None):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            if tip:
                a.setToolTip(tip)
            a.triggered.connect(slot)
            tb.addAction(a)
            return a

        act("New", self.new_graph, "Ctrl+N", "Start an empty graph")
        act("Open…", self.open_graph, "Ctrl+O", "Open a saved graph (.json)")
        act("Save", self.save_graph, "Ctrl+S")
        act("Save as…", self.save_graph_as, "Ctrl+Shift+S")
        tb.addSeparator()

        # Templates drop-down
        tmpl_btn = QToolButton()
        tmpl_btn.setText("Templates ▾")
        tmpl_btn.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(tmpl_btn)
        for title, desc, _fn in templates.TEMPLATES:
            a = menu.addAction(title)
            a.setToolTip(desc)
            a.triggered.connect(lambda checked=False, t=title: self.load_template(t))
        tmpl_btn.setMenu(menu)
        tb.addWidget(tmpl_btn)
        tb.addSeparator()

        act("Validate", self.validate_graph, "F5",
            "Check shapes and that the graph can be turned into code")
        act("Simulate flow", self.simulate_flow, "F6",
            "Animate the tensor as it passes through each layer")
        act("Fit view", self.view.fit_all, "F",
            "Fit the whole graph in the viewport")
        tb.addSeparator()

        export = act("Export training pipeline…", self.export_pipeline,
                     "Ctrl+E", "Generate model.py, dataset, train.py, "
                     "predict.py and config into a folder")
        # Make export visually primary via toolbar button styling
        w = tb.widgetForAction(export)
        if w is not None:
            w.setObjectName("primary")
            w.setStyleSheet(
                "QToolButton{background:#4f8cff;color:#0d0e12;font-weight:600;"
                "border-radius:6px;padding:5px 12px;}"
                "QToolButton:hover{background:#6ea1ff;}")

    # --------------------------------------------------------------- slots
    def _on_node_selected(self, node_id):
        self.props.set_node(self.scene, node_id)
        if node_id is not None:
            self.flow.highlight_node(node_id)

    def _on_table_row(self, node_id: int):
        self.scene.select_node(node_id)
        self.props.set_node(self.scene, node_id)
        item = self.scene.node_items.get(node_id)
        if item:
            self.view.ensureVisible(item, 80, 80)

    def _palette_double(self, item, _col):
        key = item.data(0, Qt.UserRole)
        if not key:
            return
        centre = self.view.mapToScene(self.view.viewport().rect().center())
        # small cascade so repeated double-clicks don't stack exactly
        n = len(self.scene.graph.nodes)
        pos = QPointF(centre.x() + (n % 5) * 24 - 48,
                      centre.y() + (n % 5) * 18 - 36)
        self.scene.add_node(key, pos)

    def _on_tab_changed(self, _ix: int):
        on_builder = self.tabs.currentWidget() is self.builder
        for d in (self.palette_dock, self.props_dock, self.flow_dock):
            d.setVisible(on_builder)
        if on_builder:
            self._update_status()
        else:
            self.statusBar().showMessage(
                "Inspector: pick a working directory, paste the code that "
                "loads your model, then Load & visualize.")

    # --------------------------------------------------------------- status
    def _update_status(self):
        if self.tabs.currentWidget() is not self.builder:
            return
        g = self.scene.graph
        n_layers = len(g.nodes)
        if n_layers == 0:
            self.statusBar().showMessage(
                "Empty graph — drag an Input layer onto the canvas or pick a "
                "template.")
            return
        issues = g.recompute()
        if issues:
            extra = f"  (+{len(issues) - 1} more)" if len(issues) > 1 else ""
            self.statusBar().showMessage(f"⚠ {issues[0]}{extra}")
        else:
            p = g.total_params()
            self.statusBar().showMessage(
                f"✓ Shapes valid · {n_layers} layers · "
                f"{p:,} trainable parameters")

    # --------------------------------------------------------------- actions
    def _confirm_discard(self) -> bool:
        if not self.scene.graph.nodes:
            return True
        r = QMessageBox.question(
            self, "Replace current graph?",
            "This will replace the graph currently on the canvas.\n"
            "Unsaved changes will be lost. Continue?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        return r == QMessageBox.Yes

    def _install_graph(self, g: Graph, path: str | None = None):
        self.scene.graph = g
        self.scene.rebuild_from_graph()
        self.props.set_node(None, None)
        self.view.fit_all()
        self._current_path = path
        self._update_status()

    def new_graph(self):
        if not self._confirm_discard():
            return
        self._install_graph(Graph())
        self.statusBar().showMessage("New empty graph.")

    def load_template(self, title: str):
        if not self._confirm_discard():
            return
        try:
            g = templates.build(title)
        except Exception as e:                                # noqa: BLE001
            QMessageBox.critical(self, "Template error",
                                 f"Could not build template:\n{e}")
            return
        self._install_graph(g)
        self.statusBar().showMessage(f"Loaded template: {title}")

    def open_graph(self):
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open graph", "", "Model graphs (*.json);;All files (*)")
        if not path:
            return
        try:
            g = Graph.load(path)
        except Exception as e:                                # noqa: BLE001
            QMessageBox.critical(self, "Could not open",
                                 f"Failed to load graph:\n{e}")
            return
        self._install_graph(g, path)
        self.statusBar().showMessage(f"Opened {os.path.basename(path)}")

    def save_graph(self):
        if self._current_path:
            self._write_graph(self._current_path)
        else:
            self.save_graph_as()

    def save_graph_as(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save graph", "model_graph.json",
            "Model graphs (*.json);;All files (*)")
        if not path:
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        self._write_graph(path)

    def _write_graph(self, path: str):
        try:
            self.scene.graph.save(path)
        except Exception as e:                                # noqa: BLE001
            QMessageBox.critical(self, "Could not save",
                                 f"Failed to save graph:\n{e}")
            return
        self._current_path = path
        self.statusBar().showMessage(f"Saved {os.path.basename(path)}")

    def validate_graph(self):
        g = self.scene.graph
        if not g.nodes:
            QMessageBox.information(self, "Validate", "The graph is empty.")
            return
        issues = g.recompute()
        self.scene.recompute()
        if issues:
            QMessageBox.warning(
                self, "Validation issues",
                "The following problems must be fixed:\n\n• "
                + "\n• ".join(issues[:12])
                + ("" if len(issues) <= 12 else f"\n…and {len(issues)-12} more"))
            return
        # Also try real code generation, the strictest check.
        try:
            generate_model_source(g)
        except CodegenError as e:
            QMessageBox.warning(self, "Validation issues",
                                f"Shapes are fine, but code generation "
                                f"reported:\n\n{e}")
            return
        except Exception:                                     # noqa: BLE001
            QMessageBox.critical(self, "Validation error",
                                 traceback.format_exc(limit=4))
            return
        QMessageBox.information(
            self, "Validation",
            f"✓ All good.\n\nLayers: {len(g.nodes)}\n"
            f"Trainable parameters: {g.total_params():,}\n\n"
            f"The graph compiles cleanly to PyTorch code and is ready to "
            f"export.")

    def simulate_flow(self):
        g = self.scene.graph
        if not g.nodes:
            self.statusBar().showMessage("Nothing to simulate — graph is empty.")
            return
        issues = g.recompute()
        if issues:
            QMessageBox.warning(self, "Cannot simulate",
                                "Fix shape errors first:\n\n• "
                                + "\n• ".join(issues[:8]))
            return
        self.flow.start_animation()
        self.statusBar().showMessage(
            "Simulating tensor flow — watch the highlighted rows / nodes. "
            "Press F6 again to restart.")

    def export_pipeline(self):
        g = self.scene.graph
        if not g.nodes:
            QMessageBox.information(self, "Export",
                                    "Build a model first (or load a template).")
            return
        issues = g.recompute()
        if issues:
            QMessageBox.warning(self, "Cannot export",
                                "Fix these problems first:\n\n• "
                                + "\n• ".join(issues[:8]))
            return
        dlg = ExportDialog(g, self)
        dlg.exec()
