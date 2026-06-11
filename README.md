# Medical Model Studio

A desktop GUI for visually designing, validating and training PyTorch models
on medical images — segmentation, classification and object detection.

You build the network as a flowchart by dragging layers onto a canvas. Given
an input tensor shape, the studio simulates how the tensor's shape evolves
through every layer, live, as you edit. When the model is ready you point the
app at your image and label folders, pick an output directory, and it exports
a complete, self-contained training pipeline (model code, dataset loaders,
losses, training and prediction scripts, config) together with the exact
command to start training. A second tab visualizes *existing* models: paste
the Python code you normally use to load a model, and the studio traces it
and draws the full flowchart with the tensor shape at every layer.

![Builder](docs/screenshot_builder.png)

## Install & run

Python 3.9+ is recommended.

```bash
cd medical_model_studio
pip install -r requirements.txt
python main.py
```

Note that PyTorch is only required by the **Model Inspector** tab and by the
training pipelines you export. The visual builder, shape simulation and
export all work even before torch is installed, so on a slow connection you
can start designing immediately and install torch later.

If Linux complains about Qt platform plugins, install the system OpenGL
libraries (`sudo apt install libgl1 libegl1`) or run with
`QT_QPA_PLATFORM=xcb`.

## Tab 1 — Model Builder

The left panel lists every available layer grouped by category: convolutions
(1D/2D/3D, transposed, depthwise-separable), pooling (max/avg/adaptive/global),
normalization (batch/instance/group/layer), a dozen activations, linear and
reshape ops, upsampling and pixel-shuffle, merge nodes (concat, add,
multiply), regularization, ready-made blocks (DoubleConv, encoder Down,
decoder Up with skip connections, residual blocks, squeeze-excitation,
attention gates) and task heads for segmentation, classification and
detection. Drag a layer onto the canvas or double-click it; drag from an
output socket to an input socket to connect; select a node to edit its
parameters on the right.

Every graph starts from an **Input** node whose `shape` parameter is the
tensor shape *without* the batch dimension — for example `1, 256, 256` for
single-channel 2D images or `1, 64, 64, 64` for 3D volumes. From there the
studio recomputes the output shape of every layer on every edit and shows it
on the node itself, in the *Tensor shape flow* table, and flags any
incompatibility in red with an explanation (wrong channel count, spatial size
reaching zero, concat mismatch, and so on). **Simulate flow** (F6) animates a
tensor stepping through the network layer by layer. **Validate** (F5)
additionally compiles the graph to real PyTorch code in memory to guarantee
the export will work.

The **Templates** menu ships working starting points: U-Net 2D, small U-Net
3D, Attention U-Net, a ResNet-style classifier, a tiny CNN, and a one-stage
anchor-based detector. Graphs save/load as `.json` so you can version and
share designs.

## Exporting a training pipeline

Press **Export training pipeline…** (Ctrl+E). Choose the task, then the data:

For **segmentation** you select an images directory and a masks directory.
Pairs are matched by file stem:

```
data/images/patient001.nii.gz      data/masks/patient001.nii.gz
data/images/scan_17.png            data/masks/scan_17.png
```

Volumes (`.nii`, `.nii.gz`, multi-frame `.dcm`, 3D `.npy`) feeding a 2D model
can either use the middle slice or be expanded into all slices — the dialog
has a switch. Masks contain integer class indices (0 = background).

For **classification** you select one images directory organised either as
one sub-folder per class:

```
data/images/glioma/…   data/images/meningioma/…   data/images/healthy/…
```

or as a flat folder plus a `labels.csv` with `filename,label` rows.

For **detection** you select an images directory and either a directory of
per-image JSON annotations (`{"boxes": [[x1,y1,x2,y2], …], "labels": [0, …]}`
in pixel coordinates, one file per image with the same stem) or a single CSV
with `filename,x1,y1,x2,y2,label` rows.

Then set the training options (epochs, batch size, learning rate, optimizer,
scheduler, loss, validation split, normalization, augmentation, mixed
precision) and pick the output directory. The studio writes:

```
out_dir/
├── model.py            ← your flowchart as clean PyTorch code, shape-commented
├── dataset.py          ← readers for png/jpg/npy/nii/nii.gz/dcm + augmentation
├── losses.py           ← Dice/CE/Focal, detection loss with anchor decoding
├── train.py            ← training loop, AMP, checkpoints, CSV log, TensorBoard
├── predict.py          ← run the best checkpoint on a folder of new images
├── make_dummy_data.py  ← generates synthetic data for an instant smoke test
├── config.json         ← every setting you chose, editable later
├── requirements.txt
├── README.md           ← data layout + commands, tailored to your task
└── graph.json          ← the flowchart itself, re-openable in the studio
```

A success dialog shows the directory and the command to start training:

```bash
cd /path/to/out_dir
pip install -r requirements.txt
python train.py --config config.json
```

`train.py` prints progress per epoch, writes `checkpoints/best.pt` and
`last.pt`, logs metrics to `training_log.csv`, and on completion prints the
ready-to-run `predict.py` command. To verify everything end-to-end without
real data, run `python make_dummy_data.py` first — it fabricates a small
synthetic dataset matching your config and rewires the config to use it.

## Tab 2 — Model Inspector (visualize existing models)

Pick the working directory that contains your model code/weights, enter the
input shape *including* batch (for example `1, 1, 256, 256`), and paste the
Python you normally use to construct the model — the snippet just has to
leave the network in a variable called `model`:

```python
# a torchvision model
import torchvision
model = torchvision.models.resnet18(num_classes=3)

# or your own file in the chosen working directory
from my_model import MyUNet
model = MyUNet(in_ch=1, classes=4)
model.load_state_dict(torch.load("weights.pt", map_location="cpu"))

# or a model previously exported by this studio
from model import build_model
model = build_model()
```

Click **Load & visualize**. The studio traces the model with `torch.fx`
(falling back to forward hooks for models fx cannot trace symbolically) and
draws the full flowchart: every layer with its class, key hyper-parameters,
parameter count, and the exact output tensor shape, plus a table view
underneath. Selecting a table row jumps to the node. The code is executed
locally with no sandbox — only paste code you trust, the same as running it
yourself.

## Troubleshooting

`ImportError: torch` in the Inspector means torch isn't installed yet —
`pip install torch` (see pytorch.org for the right CUDA build). If a model
loads but fx tracing fails on dynamic control flow, the hook-based fallback
still produces the layer-by-layer chain. `torch.load` of full pickled models
may need `weights_only=False` on newer torch versions — prefer loading
`state_dict`s. On headless servers run the GUI with
`QT_QPA_PLATFORM=offscreen` only for testing; it is a desktop app.
