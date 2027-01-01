# Flake Hunter

I was tired of searching for the same flake every time I put a wafer back under the microscope. Flake Hunter maps the wafer once, finds the flakes on it, and takes you back to the ones you picked, even if the wafer is put back at a different angle.

![Flake map](flake-map.jpg)

*The project's own network on a photo from the 2DMatGMM graphene dataset (Uslu et al., CC BY 4.0). Outlines and labels by Flake Hunter.*

Developed by Rangaraajan Muralidaran with AI-assisted coding.

## What it does

- **Map:** stitches a picture of a chip or a whole round wafer while you move the stage by hand, or scans it with a motorised stage (GRBL/G-code). It works with any camera viewer on the screen, a USB camera, image files, or a simulated microscope that needs no hardware.
- **Detect:** colour contrast for any material, the published 2DMatGMM detector, or a U-Net trained for this project (graphene, 1 to 4 layers).
- **Choose the right flake:** filters by thickness, area in µm² and shape, for example flakes with a straight edge of at least 10 µm.
- **Save the wafer:** the map, every flake and your bookmarks go into one `.wafer` file.
- **Come back to it:** open the file with the wafer under the microscope. The app finds where you are at any angle, turns the map to match, and points or drives to each flake.
- **Count particles:** counts specks by size on a bare wafer and compares two wafers, for example one from a cleanroom and one from a normal lab.

![Flakes with a straight edge](straight-edge-filter.jpg)

*Only flakes with a long straight edge, marked in yellow (photo: 2DMatGMM dataset, CC BY 4.0). No scale was set for this photo, so lengths are in pixels.*

![A turned wafer, found again](wafer-found-demo.jpg)

*Demo mode: the simulated wafer was put back turned by 137°. The map on the right was turned to match, and the arrow points to the bookmarked flake.*

## Results

### Counting graphene layers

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

### Measuring size and shape

On simulated flakes of known shape, at least 40 pixels across and with camera noise and lens blur:

| What | Result |
|---|---|
| Area | within about 1 % |
| Flakes with a straight edge | all found |
| Two parallel edges | all found, none reported on flakes without them |
| Squares and rectangles | all recognised |
| Curved flakes passing as straight | none in focus, 13 % at 40 pixels when out of focus |

Below 40 pixels, curves pass as straight more often: use a stronger lens.

### Finding a wafer again

Views of a map made from real graphene photos, turned by the computer to random angles:

| Condition | Found |
|---|---|
| Unchanged, out of focus, 35 % dimmer, or zoomed in or out | 30 of 30 each |
| 40 new dust spots in every view | 22 of 30 |
| Out of focus, dim, noisy and dusty at once | 25 of 30 |
| A different wafer | wrongly accepted 0 of 150 |

If one spot isn't recognised, the app keeps trying as you move to the next.

### Counting particles

On simulated photos with known particles, it found 98 to 100 % of those at least 3 pixels wide, measured their size to within about 6 %, and reported none on empty wafers. Poor light or focus lowers this for the smallest ones.

## Limits

- All graphene photos come from one lab's microscope, so the network has not been shown to work on other wafers or set-ups.
- It needed 383 labelled training images. 2DMatGMM needs about five per class.
- These are single training runs, so small gaps between the networks may be chance.
- It has not been compared with MaskTerial (2025).
- Finding a wafer again was tested on photos turned by the computer and in simulation, not yet on a wafer that was really taken out and put back.
- Motorised scanning and driving, including whole round wafers, have been tested in simulation only.
- Areas and lengths in µm are only as good as the scale entered for the lens. Shape filtering was checked on simulated flakes, and by eye on real ones.
- The particle counter has not yet been checked against a real particle counter. It can't tell dust from a small flake, a pit or a stain.
- No detector here can tell which material a flake is. You choose that.

## Run it (Windows)

Double-click `RUN.bat`. It installs the packages and starts the app. Or do it by hand:

```
py -m pip install -r requirements.txt
py mosaic_builder.py
```

To try it without a microscope, choose **Demo** on the start screen. In **Navigate**, the button **Demo: put the wafer back turned** shows how it finds the wafer again.

**Detectors that need a download**

- **Trained network:** get `Graphene_resnet18.onnx` from this repository's Releases page and put it in a folder called `runs`.
- **2DMatGMM:** download [Jaluus/2DMatGMM](https://github.com/Jaluus/2DMatGMM) and unzip it next to this folder.

## Find a flake for a device

Where a gate or contact crosses a flake, a straight edge keeps the gate length the same along the whole width. Two parallel edges keep the flake's width constant as well.

1. Choose the lens at the top right. Set its scale once: **Auto-calibrate** does it with a motorised stage. Otherwise use the **Length** tool on something of known length, such as a ruler slide or the camera software's scale bar, then click the scale next to the lens. The other lenses are worked out from it until you measure them.
2. In **Hunt Flakes**, run **Detect All Flakes**.
3. Under **Find the right flake**, choose the shape, the shortest useful edge and the area.
4. Click **Bookmark these**, or go through them one by one in **Navigate**.

You can change the lens while navigating: map at low zoom, then look closer at each flake.

## Scan a whole round wafer

1. Use your lowest-zoom objective and run **Auto-calibrate**.
2. In **Auto Scan**, choose **Round wafer** and click **Set edge point** at three places far apart on the edge. The app works out the size and centre.
3. Click **Start scan**. Only views that show the wafer are taken, and each flake also gets its position in mm from the wafer's centre.

| Wafer | Low zoom (5 µm per pixel) | High zoom (1.25 µm per pixel) |
|---|---|---|
| 2-inch | about 240 photos, 5 minutes | about 3,800 photos: too large for one map |
| 4-inch | about 930 photos, 20 minutes | about 14,800 photos: too large for one map |

These are estimates for a 960 × 720 pixel view with 30 % overlap. The map holds up to 10,000 pixels across, so the app lowers its detail when a wafer doesn't fit, and tells you which flakes would be too small to see. To try it without hardware, choose **…or a whole round wafer** under Demo.

## Compare two wafers for particles

![Particle comparison](particles-demo.jpg)

*Simulated wafers with known particles.*

1. Leave two bare wafers out for the same time, one in each place.
2. Photograph each at 10 or more places, with the same objective, light and focus.
3. In **Particles**, enter how many µm one pixel covers, then count each wafer's photos.

The app says how many times more particles one has, with a 95 % range. If the range includes "no difference", it says so.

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

- `REPEAT.bat` trains ResNet18 from two more random starts and reports how much the scores move.
- `FUSION.bat` shows what each network added in the affirmative ensemble, and how much of it was right.

## Files

| File | What it does |
|---|---|
| `mosaic_builder.py` | The window, stitching, navigation |
| `flake_hunter.py` | The three detectors |
| `wafer.py` | Saving a wafer and finding it again at any angle |
| `shapes.py` | Area, straight edges and shape of each flake |
| `measure_view.py` | The zoomable map, length and area tools, lens scale |
| `particles.py` | Counting particles and comparing two wafers |
| `stage_control.py` | Stage drivers and the simulated microscope |
| `flake_dl.py` | Training and scoring the network |
| `tests/` | Tests that need no microscope |

## Sources

- **Data and baseline:** J.-L. Uslu et al., *Mach. Learn.: Sci. Technol.* (2024), [10.1088/2632-2153/ad2287](https://doi.org/10.1088/2632-2153/ad2287). Dataset: [10.5281/zenodo.8042835](https://doi.org/10.5281/zenodo.8042835), CC BY 4.0. It is downloaded by the script, not included here.
- **Ideas borrowed:** ResNet backbones of different depths, focal loss and affirmative fusion, from B. Dey et al., *Deep Learning-Based Defect Classification and Detection in SEM Images* (2022), [arXiv:2206.13505](https://arxiv.org/abs/2206.13505).
- **Newer work by the 2DMatGMM group:** MaskTerial, *Digital Discovery* (2025), [10.1039/D5DD00156K](https://doi.org/10.1039/D5DD00156K).
- **Particle grades:** ISO 14644-9:2022, surface cleanliness by particle concentration.

## Licence

MIT, see [LICENSE](LICENSE). The 2DMatGMM code and dataset keep their own licences.
