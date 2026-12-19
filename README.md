# AI Classifier

A [Zitacron](https://github.com/zitacron) project · [MIT license](LICENSE)

Train an image classifier on your own folders. Start with a CPU and a small offline model, fine-tune MobileNet, or use ConvNeXt V2 Base for real versus AI-generated images. Folder names become labels, so the same trainer works for two or more classes.

This repository contains training code. You supply the images and train the weights. A model's scores depend on its training data and do not prove how an image was made.

## Try it on a CPU

Use Python 3.11 or 3.12 in a new environment. From the repository root, run the following on Linux or macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and then `.\.venv\Scripts\Activate.ps1`.

For a CPU-only installation on Linux or Windows, install PyTorch first.

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

For macOS or an accelerator build, use the [PyTorch installer](https://pytorch.org/get-started/locally/) for your platform instead. Then install the remaining dependencies and try a complete run.

```bash
python -m pip install -r requirements.txt
python classifier.py demo demo
python classifier.py train --data demo --device cpu --epochs 2 --output runs/demo
python classifier.py evaluate --data demo --checkpoint runs/demo/best.pt
python classifier.py predict demo/blue/0.png --checkpoint runs/demo/best.pt
```

The demo generates 40 red and blue squares locally. It checks the training and prediction pipeline. Its accuracy says nothing about real-world images. The demo command requires a new folder.

## Train on your images

Put images in a folder for each class. For example, a real versus AI dataset might look like this.

```text
data/
  real/
    camera-001.jpg
    camera-002.jpg
  ai/
    generated-001.png
    generated-002.png
```

Use at least two images per class for an automatic split. A useful classifier typically needs many more. The trainer holds out 20% of each class by default, with at least one example on each side. Set `--seed` and `--val-fraction` to control the split. For the two folders `real` and `ai`, the labels are real = 0 and ai = 1. Other class names are sorted alphabetically.

```bash
python classifier.py train --data data --epochs 10
python classifier.py evaluate --data data
python classifier.py predict photo.jpg
```

For predefined splits, use `data/train/<class>/` and `data/val/<class>/` with matching classes. Reserve `train` and `val` for split names. Keep output folders outside the dataset. Files are indexed by path and decoded in batches. All images are converted to RGB and resized to a square.

**For a meaningful evaluation**, separate related images before training. Keep crops, near duplicates and different versions of the same image together. For AI detection, hold back entire generators or image sources. Check whether compression, dimensions or watermarks give away the label. Evaluate once on an independent folder with the same classes.

```bash
python classifier.py evaluate --held-out test
```

Evaluation reports accuracy and recall per class. Prediction returns a label and softmax scores. These scores can be overconfident on unfamiliar images.

## Choose a model and memory budget

| Model | Default size | When to use it |
| --- | ---: | --- |
| `tiny` | 64 px | Small CPU runs, offline training and pipeline checks |
| `mobile` | 160 px | MobileNetV3 Small for a lightweight transfer learning baseline |
| `convnext` | 384 px | ConvNeXt V2 Base for larger experiments with more memory |

The defaults are `--model tiny --batch 4 --workers 0 --device auto`. Auto tries CUDA, then Apple MPS, then CPU. Select a device with `--device cpu`, `--device mps`, `--device cuda` or `--device cuda:1`. An explicit unavailable device raises an error. One run uses one device. Hardware must support a compatible PyTorch build.

Start with a small batch if memory is tight. The following command processes one image at a time and accumulates gradients for up to eight images per optimizer step.

```bash
python classifier.py train --data data --device cpu --batch 1 --accumulate 8 --output runs/small
```

For transfer learning, start with a frozen backbone. Only the classifier weights will update. The first use of `--pretrained` downloads ImageNet weights through timm. Check the terms of any weights you use.

```bash
python classifier.py train --data data --model mobile --pretrained --freeze --batch 2 --output runs/mobile
```

To fine-tune ConvNeXt V2 Base, try this on a machine with sufficient memory.

```bash
python classifier.py train --data data --model convnext --pretrained --batch 2 --accumulate 8 --lr 0.0003 --mixup 0.3 --output runs/convnext
```

With pretrained weights the backbone uses one tenth of the classifier learning rate. Full ConvNeXt training uses gradient checkpointing. CUDA uses bfloat16 autocast where supported. Optional `--ema 0.999` averages weights for validation and costs an extra model copy. Leave EMA off to save memory. Reduce `--batch`, reduce `--size` or choose a smaller model if you run out of memory. Use `python classifier.py train --help` for all options.

## Continue a run

Each run writes `best.pt` for inference and `last.pt` for resuming at an epoch boundary. The default run folder is `runs/default`. Existing runs are protected against accidental overwrite.

```bash
python classifier.py train --data data --output runs/mobile --resume --epochs 15 --batch 2
python classifier.py predict photo.jpg --checkpoint runs/mobile/best.pt
```

Here 15 is the total epoch count. Resume restores the saved model configuration, optimizer, class order, split settings and optional EMA. Supply the desired batch size, accumulation, workers and device again. Keep both checkpoint files together. The split check detects renamed, added or removed image paths. It cannot detect edits to image contents. Only load trusted checkpoints produced by this trainer.

## Optional real versus AI sample

If you already have labeled images, skip this step. To sample the [Zitacron real vs AI corpus](https://huggingface.co/datasets/Zitacron/real-vs-ai-corpus), first review the dataset card and the individual sources' license and attribution requirements.

```bash
python -m pip install "datasets>=3"
python sample_corpus.py sample-data --per-class 100 --max-rows 10000
python classifier.py train --data sample-data --model mobile --pretrained --output runs/sample
```

The sampler streams a pinned dataset revision, writes PNG images and records source and license metadata in `sources.jsonl`. Choose a new folder outside any existing image dataset. The row limit bounds examples inspected, not bytes downloaded. Parquet shards can be several GB. A partial sample produces an error and leaves its files for inspection. A small sample may represent only a few sources.

## Tests

Run `python -m unittest -v` to exercise CPU training, checkpoint reload, resume, split checks, multiclass evaluation, gradient accumulation and the sampler with local fixtures. No GPU, account, pretrained weights or dataset download is required for the tests.

## License

Copyright (c) 2026 Zitacron. The [MIT license](LICENSE) covers the code in this repository. Datasets, third-party libraries and pretrained weights have their own terms.
