# ResNet-18 on CIFAR-100

A PyTorch training example for an HPC course.
[`train.py`](train.py) trains ResNet-18 (a CNN with 11M
parameters) from scratch on CIFAR-100 (60k 32x32 images in 100 classes: 500
training and 100 test images per class). It is
a single, self-contained script that runs unchanged on a laptop or on a GPU
server.

## Setup

```sh
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

This needs Python 3.9 or newer, and installs torch 2.5 or newer. Current
PyTorch releases have no builds for Intel Macs.

The script uses an NVIDIA GPU if there is one, otherwise the Apple GPU or the
CPU, and prints a `Device: ...` line. On NVIDIA GPUs it trains with mixed
precision.

## Train

Run from the repository root:

```sh
python train.py
```

The dataset is downloaded on the first run (see
[below](#where-data-and-results-are-stored)). The script evaluates on the test
set after every epoch, and writes the final weights to `resnet18.pth` and
`results.json` at the end. With the defaults it reaches about 75% test
accuracy (75.2% in a reference run on an Apple M-series GPU, 14 minutes).

It uses SGD with Nesterov momentum and a cosine learning rate schedule. Every
setting can be changed with a flag, e.g.
`python train.py --epochs 50 --lr 0.05`:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--epochs` | `30` | Passes over the training set |
| `--batch-size` | `128` | Images per training step |
| `--lr` | `0.1` | Peak learning rate (SGD, cosine schedule) |
| `--weight-decay` | `5e-4` | L2 regularization strength |
| `--seed` | `0` | Random seed |
| `--num-workers` | `4` | Data loading processes |
| `--data-dir` | `data` | Where CIFAR-100 is stored, or downloaded to |
| `--output-dir` | `outputs/cifar100` | Where checkpoints, weights and results are written |
| `--save-every` | `10` | Keep `epoch_NNN.pth` every N epochs; `0` keeps none |
| `--resume` | none | Checkpoint to continue training from (needs the same settings) |

## Checkpoints and resuming

The script writes its checkpoints to `<output-dir>/checkpoints/`:

| File | Written |
| --- | --- |
| `last.pth` | After every epoch (overwritten) |
| `best.pth` | When an epoch has the highest test accuracy so far, counting epochs before a resume |
| `epoch_NNN.pth` | Every `--save-every` epochs (kept) |

Every checkpoint holds the full training state (model, optimizer, learning
rate schedule, epoch and history). To continue a run, pass one to `--resume`
with the same settings:

```sh
python train.py --resume outputs/cifar100/checkpoints/last.pth
```

Training continues with the epoch after the checkpoint's. A checkpoint saved
with different settings (epochs, batch size, learning rate, weight decay or
seed) is refused with an error, because the learning rate schedule depends on
them. Without `--resume`, training starts from scratch and overwrites the
files in `--output-dir`, so give every new run its own folder.

## Where data and results are stored

| | Flag | Default | Contents |
| --- | --- | --- | --- |
| Dataset | `--data-dir` | `data/` | The training and test images |
| Results | `--output-dir` | `outputs/cifar100/` | `checkpoints/`, `results.json` and `resnet18.pth` |

`results.json` holds the settings and, for every epoch, the training loss,
test accuracy, time and images/s.

Relative paths are resolved from the folder you run the command in, not from
where the script is. Run the commands from the repository root so every run
uses the same `data/` and `outputs/` folders. Both folders are ignored by git.

**CIFAR-100 is downloaded automatically** the first time it is needed, into
`--data-dir`. This creates two entries, about 355 MB in total:

- `cifar-100-python.tar.gz`: the downloaded archive (about 169 MB).
- `cifar-100-python/`: the extracted files the script reads (about 186 MB).

Later runs find the extracted files and skip the download. The archive is not
read again, so you can delete it to save space; it is only useful for
re-extracting the folder without downloading if the folder is lost.

No pretrained weights are downloaded: the model trains from scratch.
