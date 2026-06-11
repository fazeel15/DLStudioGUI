"""Export dialog: choose data folders + hyper-parameters per task, then write
model.py / dataset.py / losses.py / train.py / predict.py / config.json /
make_dummy_data.py / requirements.txt / README.md / graph.json to the chosen
output directory and show the command to start training.
"""

from __future__ import annotations

import os

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox,
                               QPlainTextEdit, QPushButton, QRadioButton,
                               QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from . import codegen_pipeline as pipe
from .codegen_model import CodegenError, generate_model_source
from .graph import Graph


# --------------------------------------------------------------------------- #
class DirPicker(QWidget):
    def __init__(self, placeholder: str, file_mode=False, file_filter=""):
        super().__init__()
        self.file_mode = file_mode
        self.file_filter = file_filter
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        btn = QPushButton("Browse…")
        btn.clicked.connect(self._browse)
        lay.addWidget(self.edit, 1)
        lay.addWidget(btn)

    def _browse(self):
        if self.file_mode:
            p, _ = QFileDialog.getOpenFileName(self, "Choose file",
                                               filter=self.file_filter)
        else:
            p = QFileDialog.getExistingDirectory(self, "Choose folder")
        if p:
            self.edit.setText(p)

    def text(self) -> str:
        return self.edit.text().strip()


# --------------------------------------------------------------------------- #
class ExportDialog(QDialog):
    def __init__(self, graph: Graph, parent=None):
        super().__init__(parent)
        self.graph = graph
        self.setWindowTitle("Export training pipeline")
        self.setMinimumWidth(640)
        outer = QVBoxLayout(self)

        # ---- task ---------------------------------------------------------
        task_box = QGroupBox("Task")
        tb = QHBoxLayout(task_box)
        self.task = QComboBox()
        self.task.addItems(["segmentation", "classification", "detection"])
        tb.addWidget(QLabel("Train this model for:"))
        tb.addWidget(self.task, 1)
        outer.addWidget(task_box)
        self.task.setCurrentText(self._guess_task())

        # ---- data (stacked per task) ---------------------------------------
        data_box = QGroupBox("Data")
        db = QVBoxLayout(data_box)
        self.stack = QStackedWidget()
        db.addWidget(self.stack)

        # segmentation page
        seg = QWidget()
        sf = QFormLayout(seg)
        self.seg_images = DirPicker("folder with images / volumes")
        self.seg_masks = DirPicker("folder with masks (same file stems)")
        sf.addRow("images folder", self.seg_images)
        sf.addRow("masks folder", self.seg_masks)
        self.vol2d = QComboBox()
        self.vol2d.addItems(["middle", "all_slices"])
        self.vol2d.setToolTip("How to feed 3D volumes to a 2D model")
        sf.addRow("3D volumes → 2D", self.vol2d)
        self.stack.addWidget(seg)

        # classification page
        cls = QWidget()
        cf = QFormLayout(cls)
        self.cls_images = DirPicker("root folder of images")
        cf.addRow("images folder", self.cls_images)
        mode_row = QWidget()
        mr = QHBoxLayout(mode_row)
        mr.setContentsMargins(0, 0, 0, 0)
        self.cls_subfolders = QRadioButton("class sub-folders")
        self.cls_csv_radio = QRadioButton("CSV (filename,label)")
        self.cls_subfolders.setChecked(True)
        mr.addWidget(self.cls_subfolders)
        mr.addWidget(self.cls_csv_radio)
        mr.addStretch(1)
        cf.addRow("labels from", mode_row)
        self.cls_csv = DirPicker("labels.csv", file_mode=True,
                                 file_filter="CSV (*.csv)")
        self.cls_csv.setEnabled(False)
        self.cls_csv_radio.toggled.connect(self.cls_csv.setEnabled)
        cf.addRow("labels CSV", self.cls_csv)
        self.stack.addWidget(cls)

        # detection page
        det = QWidget()
        df = QFormLayout(det)
        self.det_images = DirPicker("folder with images")
        df.addRow("images folder", self.det_images)
        self.det_ann = DirPicker("folder of per-image .json files, or one .csv")
        ann_btns = QWidget()
        ab = QHBoxLayout(ann_btns)
        ab.setContentsMargins(0, 0, 0, 0)
        pick_csv = QPushButton("…or pick CSV")
        pick_csv.clicked.connect(self._pick_det_csv)
        ab.addWidget(self.det_ann, 1)
        ab.addWidget(pick_csv)
        df.addRow("annotations", ann_btns)
        self.stack.addWidget(det)

        self.task.currentIndexChanged.connect(self.stack.setCurrentIndex)
        self.stack.setCurrentIndex(self.task.currentIndex())
        outer.addWidget(data_box)

        # ---- training ------------------------------------------------------
        hp_box = QGroupBox("Training")
        hf = QFormLayout(hp_box)
        self.num_classes = QSpinBox()
        self.num_classes.setRange(1, 10000)
        self.num_classes.setValue(self._guess_classes())
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 100000)
        self.epochs.setValue(50)
        self.batch = QSpinBox()
        self.batch.setRange(1, 4096)
        self.batch.setValue(4)
        self.lr = QDoubleSpinBox()
        self.lr.setDecimals(6)
        self.lr.setRange(1e-7, 10.0)
        self.lr.setSingleStep(1e-4)
        self.lr.setValue(1e-3)
        self.optimizer = QComboBox()
        self.optimizer.addItems(["adamw", "adam", "sgd"])
        self.scheduler = QComboBox()
        self.scheduler.addItems(["cosine", "step", "plateau", "none"])
        self.loss = QComboBox()
        self.loss.addItems(["dice_ce", "dice", "ce", "focal"])
        self.val_split = QDoubleSpinBox()
        self.val_split.setRange(0.0, 0.9)
        self.val_split.setSingleStep(0.05)
        self.val_split.setValue(0.2)
        self.workers = QSpinBox()
        self.workers.setRange(0, 64)
        self.normalization = QComboBox()
        self.normalization.addItems(["zscore", "minmax", "none"])
        self.amp = QCheckBox("mixed precision on GPU (AMP)")
        self.amp.setChecked(True)
        self.augment = QCheckBox("augmentation (flips / rot90 / intensity)")
        self.augment.setChecked(True)
        hf.addRow("num classes", self.num_classes)
        hf.addRow("epochs", self.epochs)
        hf.addRow("batch size", self.batch)
        hf.addRow("learning rate", self.lr)
        hf.addRow("optimizer", self.optimizer)
        hf.addRow("scheduler", self.scheduler)
        self.loss_label = QLabel("seg. loss")
        hf.addRow(self.loss_label, self.loss)
        hf.addRow("validation split", self.val_split)
        hf.addRow("normalization", self.normalization)
        hf.addRow("data workers", self.workers)
        hf.addRow("", self.amp)
        hf.addRow("", self.augment)
        outer.addWidget(hp_box)

        def _loss_vis(_=None):
            on = self.task.currentText() == "segmentation"
            self.loss.setVisible(on)
            self.loss_label.setVisible(on)
        self.task.currentTextChanged.connect(_loss_vis)
        _loss_vis()

        # ---- output --------------------------------------------------------
        out_box = QGroupBox("Output")
        of = QFormLayout(out_box)
        self.out_dir = DirPicker("empty folder to receive the pipeline")
        self.exp_name = QLineEdit("my_experiment")
        of.addRow("output folder", self.out_dir)
        of.addRow("experiment name", self.exp_name)
        outer.addWidget(out_box)

        # ---- buttons ---------------------------------------------------------
        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        export = QPushButton("Export pipeline")
        export.setObjectName("primary")
        export.clicked.connect(self._do_export)
        btns.addWidget(cancel)
        btns.addWidget(export)
        outer.addLayout(btns)

    # ----------------------------------------------------------------- helpers
    def _guess_task(self) -> str:
        keys = {n.key for n in self.graph.nodes.values()}
        if "DetectionHead2d" in keys:
            return "detection"
        if "ClassificationHead" in keys:
            return "classification"
        return "segmentation"

    def _guess_classes(self) -> int:
        for n in self.graph.nodes.values():
            if "num_classes" in n.params:
                try:
                    return max(1, int(n.params["num_classes"]))
                except (TypeError, ValueError):
                    pass
        return 2

    def _pick_det_csv(self):
        p, _ = QFileDialog.getOpenFileName(self, "Annotations CSV",
                                           filter="CSV (*.csv)")
        if p:
            self.det_ann.edit.setText(p)

    # ----------------------------------------------------------------- export
    def _collect_ui(self) -> dict:
        t = self.task.currentText()
        ui = {
            "task": t,
            "num_classes": self.num_classes.value(),
            "epochs": self.epochs.value(),
            "batch_size": self.batch.value(),
            "learning_rate": self.lr.value(),
            "optimizer": self.optimizer.currentText(),
            "scheduler": self.scheduler.currentText(),
            "val_split": self.val_split.value(),
            "num_workers": self.workers.value(),
            "amp": self.amp.isChecked(),
            "augment": self.augment.isChecked(),
            "normalization": self.normalization.currentText(),
            "volume_to_2d": self.vol2d.currentText(),
        }
        if t == "segmentation":
            ui["images_dir"] = self.seg_images.text()
            ui["masks_dir"] = self.seg_masks.text()
            ui["loss"] = self.loss.currentText()
        elif t == "classification":
            ui["images_dir"] = self.cls_images.text()
            ui["labels_csv"] = (self.cls_csv.text()
                                if self.cls_csv_radio.isChecked() else "")
        else:
            ui["images_dir"] = self.det_images.text()
            ui["annotations"] = self.det_ann.text()
        return ui

    def _do_export(self):
        out_dir = self.out_dir.text()
        if not out_dir:
            QMessageBox.warning(self, "Missing output folder",
                                "Please choose an output folder for the "
                                "pipeline files.")
            return
        # validate graph & generate model first (fails fast with clear message)
        try:
            model_src = generate_model_source(self.graph,
                                              class_name="GeneratedModel")
        except CodegenError as e:
            QMessageBox.critical(self, "Model not ready", str(e))
            return

        ui = self._collect_ui()
        if not ui.get("images_dir"):
            r = QMessageBox.question(
                self, "No data folder selected",
                "No images folder was chosen. Export anyway?\n\n"
                "You can fill the paths in config.json later, or run\n"
                "make_dummy_data.py to generate a synthetic smoke-test set.",
                QMessageBox.Yes | QMessageBox.No)
            if r != QMessageBox.Yes:
                return

        try:
            os.makedirs(out_dir, exist_ok=True)
            cfg = pipe.build_config(self.graph, ui)
            cfg["run_dir"] = out_dir
            cfg["experiment"] = self.exp_name.text().strip() or "experiment"

            with open(os.path.join(out_dir, "model.py"), "w") as f:
                f.write(model_src)
            for name, src in pipe.PIPELINE_FILES.items():
                with open(os.path.join(out_dir, name), "w") as f:
                    f.write(src)
            import json as _json
            with open(os.path.join(out_dir, "config.json"), "w") as f:
                _json.dump(cfg, f, indent=2)
            with open(os.path.join(out_dir, "README.md"), "w") as f:
                f.write(pipe.render_readme(cfg["experiment"], cfg, out_dir,
                                           self.graph.total_params()))
            self.graph.save(os.path.join(out_dir, "graph.json"))
        except OSError as e:
            QMessageBox.critical(self, "Export failed", str(e))
            return

        SuccessDialog(out_dir, self).exec()
        self.accept()


# --------------------------------------------------------------------------- #
class SuccessDialog(QDialog):
    def __init__(self, out_dir: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Pipeline exported ✓")
        self.setMinimumWidth(620)
        lay = QVBoxLayout(self)

        ok = QLabel("✓ Training pipeline exported successfully")
        ok.setObjectName("ok")
        f = QFont()
        f.setPointSize(13)
        f.setBold(True)
        ok.setFont(f)
        lay.addWidget(ok)

        lay.addWidget(QLabel("Output directory:"))
        path_lab = QLineEdit(out_dir)
        path_lab.setReadOnly(True)
        lay.addWidget(path_lab)

        lay.addWidget(QLabel("Run these commands to start training:"))
        cmd = ('cd "{d}"\n'
               "pip install -r requirements.txt\n"
               "python make_dummy_data.py   # optional: synthetic smoke-test "
               "data\n"
               "python train.py --config config.json").format(d=out_dir)
        self.cmd_box = QPlainTextEdit(cmd)
        self.cmd_box.setReadOnly(True)
        mono = QFont("monospace")
        mono.setStyleHint(QFont.Monospace)
        self.cmd_box.setFont(mono)
        self.cmd_box.setFixedHeight(96)
        lay.addWidget(self.cmd_box)

        hint = QLabel("After training, run inference with:  "
                      "python predict.py --config config.json --input "
                      "<folder>\nCheckpoints (best.pt / last.pt) and "
                      "training_log.csv are written next to config.json.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        btns = QHBoxLayout()
        copy = QPushButton("Copy commands")
        copy.clicked.connect(self._copy)
        open_btn = QPushButton("Open folder")
        open_btn.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(out_dir)))
        close = QPushButton("Done")
        close.setObjectName("primary")
        close.clicked.connect(self.accept)
        btns.addWidget(copy)
        btns.addWidget(open_btn)
        btns.addStretch(1)
        btns.addWidget(close)
        lay.addLayout(btns)

    def _copy(self):
        from PySide6.QtWidgets import QApplication
        QApplication.clipboard().setText(self.cmd_box.toPlainText())
