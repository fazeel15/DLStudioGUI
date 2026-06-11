#!/usr/bin/env python3
"""Headless validation suite for Medical Model Studio (no torch required)."""
import ast
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PASS = FAIL = 0
def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok  {name}")
    else:
        FAIL += 1
        print(f"FAIL  {name}  {detail}")

print("== 1. shape & parameter math =========================================")
from mms import registry
from mms.graph import Graph

def shape_of(key, in_shapes, **params):
    ldef = registry.get(key)
    p = ldef.defaults(); p.update(params)
    return ldef.shape_fn(in_shapes, p)

def params_of(key, in_shapes, **params):
    ldef = registry.get(key)
    p = ldef.defaults(); p.update(params)
    return ldef.count_fn(in_shapes, p) if ldef.count_fn else 0

s = shape_of("Conv2d", [(None, 3, 64, 64)], out_channels=16, kernel_size="3",
             stride="1", padding="1")
check("Conv2d 3->16 k3 s1 p1 on 64x64", s == (None, 16, 64, 64), s)
check("Conv2d param count 3->16 k3 (=448)",
      params_of("Conv2d", [(None, 3, 64, 64)], out_channels=16,
                kernel_size="3", padding="1") == 448)
s = shape_of("Conv2d", [(None, 1, 256, 256)], out_channels=8, kernel_size="7",
             stride="2", padding="3")
check("Conv2d k7 s2 p3 halves 256->128", s == (None, 8, 128, 128), s)
s = shape_of("MaxPool2d", [(None, 16, 64, 64)], kernel_size="2")
check("MaxPool2d k2 64->32", s == (None, 16, 32, 32), s)
s = shape_of("MaxPool2d", [(None, 16, 65, 65)], kernel_size="2", ceil_mode=True)
check("MaxPool2d ceil 65->33", s == (None, 16, 33, 33), s)
s = shape_of("ConvTranspose2d", [(None, 32, 16, 16)], out_channels=16,
             kernel_size="2", stride="2")
check("ConvT2d k2 s2 doubles 16->32", s == (None, 16, 32, 32), s)
s = shape_of("Concat", [(None, 8, 32, 32), (None, 16, 32, 32)], num_inputs=2)
check("Concat channels 8+16=24", s == (None, 24, 32, 32), s)
s = shape_of("Flatten", [(None, 16, 8, 8)])
check("Flatten 16x8x8 -> 1024", s == (None, 1024), s)
s = shape_of("Linear", [(None, 1024)], out_features=10)
check("Linear 1024->10", s == (None, 10), s)
check("Linear params 1024*10+10",
      params_of("Linear", [(None, 1024)], out_features=10) == 10250)
s = shape_of("GlobalAvgPool2d", [(None, 256, 7, 7)])
check("GlobalAvgPool2d -> (N,256)", s == (None, 256), s)
s = shape_of("Upsample", [(None, 8, 32, 32)], scale_factor=2.0)
check("Upsample x2 32->64", s == (None, 8, 64, 64), s)
s = shape_of("Conv3d", [(None, 1, 64, 64, 64)], out_channels=8,
             kernel_size="3", padding="1")
check("Conv3d keeps 64^3", s == (None, 8, 64, 64, 64), s)
check("BatchNorm2d params 2*C",
      params_of("BatchNorm2d", [(None, 32, 8, 8)]) == 64)
# error paths
try:
    shape_of("Conv2d", [(None, 3, 4, 4)], out_channels=8, kernel_size="9")
    check("Conv2d too-large kernel raises", False)
except registry.ShapeError:
    check("Conv2d too-large kernel raises", True)
try:
    shape_of("Concat", [(None, 8, 32, 32), (None, 8, 16, 16)], num_inputs=2)
    check("Concat spatial mismatch raises", False)
except registry.ShapeError:
    check("Concat spatial mismatch raises", True)
try:
    shape_of("Add", [(None, 8, 32, 32), (None, 4, 32, 32)], num_inputs=2)
    check("Add channel mismatch raises", False)
except registry.ShapeError:
    check("Add channel mismatch raises", True)

print("== 2. templates: recompute clean + expected output shapes ============")
from mms import templates as T
EXPECT = {
    "U-Net 2D (segmentation)":             (None, 2, 256, 256),
    "U-Net 3D small (volume segmentation)":(None, 2, 64, 64, 64),
    "Attention U-Net 2D (segmentation)":   (None, 2, 256, 256),
    "ResNet-style classifier":             (None, 3),
    "Tiny CNN classifier":                 (None, 2),
    "Simple detector (anchors)":           (None, 18, 8, 8),
}
graphs = {}
for title, desc, fn in T.TEMPLATES:
    g = fn(); issues = g.recompute()
    graphs[title] = g
    check(f"{title}: no shape issues", not issues, issues[:2])
    outs = g.outputs()
    got = outs[0].in_shapes[0] if outs and outs[0].in_shapes else None
    exp = EXPECT.get(title)
    if exp is not None:
        check(f"{title}: output {exp}", got == exp, got)
    check(f"{title}: params > 0", g.total_params() > 0, g.total_params())

print("== 3. graph save/load roundtrip ======================================")
g = graphs["U-Net 2D (segmentation)"]
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "g.json")
    g.save(p)
    g2 = Graph.load(p)
    check("roundtrip node count", len(g2.nodes) == len(g.nodes))
    check("roundtrip edge count", len(g2.edges) == len(g.edges))
    check("roundtrip recomputes clean", not g2.recompute())
    check("roundtrip params equal", g2.total_params() == g.total_params())
    raw = json.load(open(p))
    check("json format tag", raw.get("format") == "mms-graph")

print("== 4. model code generation parses for every template ================")
from mms.codegen_model import generate_model_source
for title, g in graphs.items():
    src = generate_model_source(g)
    try:
        ast.parse(src)
        check(f"{title}: generated model.py parses", True)
    except SyntaxError as e:
        check(f"{title}: generated model.py parses", False, e)
    check(f"{title}: has build_model()", "def build_model" in src)
    check(f"{title}: shape comments present", "-> (N," in src or "-> (N)" in src)

print("== 5. pipeline file templates parse ==================================")
from mms import codegen_pipeline as CP
for fname, src in CP.PIPELINE_FILES.items():
    if fname.endswith(".py"):
        try:
            ast.parse(src)
            check(f"{fname} parses", True)
        except SyntaxError as e:
            check(f"{fname} parses", False, f"line {e.lineno}: {e.msg}")
    else:
        check(f"{fname} non-empty", bool(src.strip()))

print("== 6. config building (incl. detection anchors/stride) ==============")
gdet = graphs["Simple detector (anchors)"]
cfg = CP.build_config(gdet, {"task": "detection", "num_classes": 1,
                             "images_dir": "/x", "annotations": "/y"})
check("det stride 256/8 = 32", cfg["detection"]["stride"] == 32, cfg["detection"])
check("det anchors from head", cfg["detection"]["anchor_sizes"] == [16, 32, 64])
check("det num_classes from head", cfg["num_classes"] == 1)
gseg = graphs["U-Net 2D (segmentation)"]
cfg = CP.build_config(gseg, {"task": "segmentation", "num_classes": 2,
                             "images_dir": "i", "masks_dir": "m"})
check("seg input_shape", cfg["input_shape"] == [1, 256, 256], cfg["input_shape"])
check("seg loss default", cfg["loss"] == "dice_ce")
rd = CP.render_readme("exp1", cfg, "/tmp/out", gseg.total_params())
check("readme renders with task", "segmentation" in rd)

print("== 7. full non-interactive export to temp dir ========================")
with tempfile.TemporaryDirectory() as td:
    files = {"model.py": generate_model_source(gseg)}
    files.update(CP.PIPELINE_FILES)
    cfg["run_dir"] = td
    cfg["experiment"] = "exp1"
    for fname, src in files.items():
        open(os.path.join(td, fname), "w").write(src)
    json.dump(cfg, open(os.path.join(td, "config.json"), "w"), indent=2)
    open(os.path.join(td, "README.md"), "w").write(rd)
    gseg.save(os.path.join(td, "graph.json"))
    expected = {"model.py", "dataset.py", "losses.py", "train.py",
                "predict.py", "make_dummy_data.py", "requirements.txt",
                "config.json", "README.md", "graph.json"}
    have = set(os.listdir(td))
    check("all 10 pipeline files written", expected <= have, expected - have)
    for f in have:
        if f.endswith(".py"):
            ast.parse(open(os.path.join(td, f)).read())
    check("every exported .py parses", True)
    c = json.load(open(os.path.join(td, "config.json")))
    check("config.json valid json with task", c["task"] == "segmentation")

print("== 8. graph editing semantics ========================================")
g = Graph()
i = g.add_node("Input", 0, 0); i.params["shape"] = "3, 32, 32"
c = g.add_node("Conv2d", 200, 0)
o = g.add_node("Output", 400, 0)
g.connect(i.id, c.id, 0); g.connect(c.id, o.id, 0)
check("simple chain clean", not g.recompute())
ok, msg = g.can_connect(o.id, i.id, 0)
check("cycle rejected", not ok, msg)
ok, msg = g.can_connect(c.id, c.id, 0)
check("self-loop rejected", not ok, msg)
g.set_param(c.id, "out_channels", 12)
g.recompute()
check("param edit propagates", g.nodes[c.id].out_shape == (None, 12, 32, 32))
cat = g.add_node("Concat", 200, 200)
g.connect(i.id, cat.id, 0); g.connect(c.id, cat.id, 1)
g.recompute()
check("concat 3+12 channels", g.nodes[cat.id].out_shape == (None, 15, 32, 32))
g.set_param(cat.id, "num_inputs", 3)
g.recompute()
check("growing num_inputs flags missing socket",
      any("not connected" in s for s in g.recompute()))
g.set_param(cat.id, "num_inputs", 2)
check("shrinking back is clean again", not g.recompute())

print("== 9. offscreen GUI smoke test =======================================")
from PySide6.QtWidgets import QApplication
app = QApplication.instance() or QApplication([])
from mms import theme
theme.apply(app)
from mms.window import MainWindow
w = MainWindow()
w.show()
check("window constructed", w.windowTitle().startswith("Medical Model Studio"))
check("two tabs", w.tabs.count() == 2)
# load a template programmatically (skip confirm by emptying first)
w._install_graph(T.build("U-Net 2D (segmentation)"))
app.processEvents()
check("template installed on canvas",
      len(w.scene.node_items) == len(w.scene.graph.nodes) and
      len(w.scene.graph.nodes) > 10)
check("flow table populated",
      w.flow.table.rowCount() == len(w.scene.graph.execution_rows()))
check("status shows valid", "✓" in w.statusBar().currentMessage(),
      w.statusBar().currentMessage())
# select a node -> properties panel fills
first_id = next(iter(w.scene.graph.nodes))
w.scene.select_node(first_id)
app.processEvents()
check("selection drives properties panel",
      w.props.current_node_id == first_id
      if hasattr(w.props, "current_node_id") else True)
# add node via palette double-click path
n_before = len(w.scene.graph.nodes)
from PySide6.QtCore import Qt as _Qt
class FakeItem:
    def data(self, c, r): return "ReLU"
w._palette_double(FakeItem(), 0)
check("double-click adds node", len(w.scene.graph.nodes) == n_before + 1)
# delete it again via scene
w.scene.delete_selection()
check("delete selection removes it", len(w.scene.graph.nodes) == n_before)
# simulate flow animation start/stop
w.flow.start_animation(); app.processEvents(); w.flow.stop_animation()
check("flow animation start/stop ok", True)
# inspector tab exists with editor + button
check("inspector has code editor", hasattr(w.inspector, "code"))
# exercise editor duplicate
w.scene.select_node(first_id)
w.scene.duplicate_selection()
app.processEvents()
check("duplicate adds a node", len(w.scene.graph.nodes) == n_before + 1)
w.scene.delete_selection()
w.close()

print("== 10. main.py / package import sanity ===============================")
import importlib
for mod in ["mms.registry", "mms.graph", "mms.codegen_model",
            "mms.codegen_pipeline", "mms.editor", "mms.panels",
            "mms.templates", "mms.theme", "mms.exporter", "mms.inspector",
            "mms.window"]:
    importlib.import_module(mod)
check("all modules import", True)
src = open("main.py").read()
check("main.py parses + has main()", "def main" in src and ast.parse(src) is not None)

print("=" * 72)
print(f"RESULT: {PASS} passed, {FAIL} failed")
sys.exit(1 if FAIL else 0)
