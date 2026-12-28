# Flake Hunter

Maps a chip under an optical microscope, finds exfoliated 2D-material flakes by colour contrast or deep learning, and guides you back to the ones you pick.

![Flake map](flake-map.jpg)

*The project's own network on a photo from the 2DMatGMM graphene dataset (Uslu et al., CC BY 4.0). Outlines and labels by Flake Hunter.*

Developed by Rangaraajan Muralidaran with AI-assisted coding.

## What it does

- **Image sources:** a region of the screen (works with any camera viewer), a USB camera, image files, or a simulated microscope and stage that needs no hardware.
- **Map:** stitches a mosaic of the chip while you move the stage by hand, or scans it with a motorised stage (GRBL/G-code).
- **Detect:** colour contrast for any material, the published 2DMatGMM detector, or a U-Net trained for this project (graphene, 1 to 4 layers).
- **Navigate:** finds the live view on the map and points to each bookmarked flake.

![Navigate](navigate-demo.jpg)

*Demo mode: the arrow points to the selected flake.*

## Results

Scored on the 1,362 test images of the public 2DMatGMM graphene set (COCO metrics, IoU 0.5), averaged over the four layer classes.

| Detector | AP50 (%) | AR50 (%) | Outlines per image |
|---|---|---|---|
| **U-Net, ResNet18 (used in the app)** | **70.7** | 77.3 | 2.6 |
| U-Net, ResNet34 | 66.8 | 77.7 | 2.7 |
| U-Net, ResNet50 | 58.9 | 72.8 | 2.9 |
| Ensemble, averaged | 69.3 | 77.3 | 2.7 |
| Ensemble, affirmative | 69.5 | 81.1 | 3.6 |
| 2DMatGMM | 55.2 | 85.6 | 4.2 |

The network makes fewer false detections than 2DMatGMM but also misses more flakes.

**Limits**

- All photos come from one lab's microscope, so the network has not been shown to work on other wafers or set-ups.
- It needed 383 labelled training images. 2DMatGMM needs about five per class.
- These are single training runs, so small gaps between the networks may be chance.
- It has not been compared with MaskTerial (2025).
- Motorised scanning and driving have been tested in simulation only.
- No detector here can tell which material a flake is. You choose that.

## Run it (Windows)

Double-click `RUN.bat`. It installs the packages and starts the app. Or do it by hand:

```
py -m pip install -r requirements.txt
py mosaic_builder.py
```

To try it without a microscope, choose **Demo** on the start screen.

**Detectors that need a download**

- **Trained network:** get `Graphene_resnet18.onnx` from this repository's Releases page and put it in a folder called `runs`.
- **2DMatGMM:** download [Jaluus/2DMatGMM](https://github.com/Jaluus/2DMatGMM) and unzip it next to this folder.

## Train the network yourself

Install PyTorch with GPU support from [pytorch.org](https://pytorch.org), then double-click `TRAIN.bat`. Or do it by hand:

```
py -m pip install -r requirements.txt
py -m pip install segmentation-models-pytorch pycocotools onnx
py flake_dl.py download
py flake_dl.py train --encoder resnet18
py flake_dl.py train --encoder resnet34
py flake_dl.py train --encoder resnet50
py flake_dl.py evaluate --gmm_repo ..\2DMatGMM-main
py flake_dl.py export
```

The dataset is about 565 MB. Each network took 38 to 48 minutes on an RTX 4060 laptop GPU.

## Sources

- **Data and baseline:** J.-L. Uslu et al., *Mach. Learn.: Sci. Technol.* (2024), [10.1088/2632-2153/ad2287](https://doi.org/10.1088/2632-2153/ad2287). Dataset: [10.5281/zenodo.8042835](https://doi.org/10.5281/zenodo.8042835), CC BY 4.0. It is downloaded by the script, not included here.
- **Ideas borrowed:** ResNet backbones of different depths, focal loss and affirmative fusion, from B. Dey et al., *Deep Learning-Based Defect Classification and Detection in SEM Images* (2022), [arXiv:2206.13505](https://arxiv.org/abs/2206.13505).
- **Newer work by the 2DMatGMM group:** MaskTerial, *Digital Discovery* (2025), [10.1039/D5DD00156K](https://doi.org/10.1039/D5DD00156K).

## Licence

MIT, see [LICENSE](LICENSE). The 2DMatGMM code and dataset keep their own licences.
