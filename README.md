# Ink from the raw CT, with no segmentation: one cube in, one cube of ink out

`ink3d.py` reads a cube of 256 voxels of raw CT (2.40 mm at 9.36 um) and writes a cube of ink of the same size. No surface is traced beforehand.
Inside the cube it finds the sheets by the "dense" output of the official DINOvol network, which stays alike along one sheet and changes on the next. Each sheet is read by two public ink networks that err in different places, argus-v3 and Studio, and the answer is written back in 3D. We trained nothing.

![Three lines of text on PHerc0125: four public readers on the unrolled sheet, and our volume read without any sheet](figures/0125.jpg)

*PHerc0125, three lines, not mirrored. Top: mean of four public readers (argus-v3, Reader v4, Reader v5, Rectina m6) on a sheet unrolled by others, both from the public repository sheetwalk. Bottom: our ink volume, computed without that sheet and only then sampled on it. argus-v3 is one of the four and is also inside our tool. The straight edges are borders of cubes, here every 128 voxels.*

## Result in short

Mean of 5 layers around the surface. AUC: 0.5 = guessing, 1 = every point of ink above every point of bare papyrus. By default cubes lie every 128 voxels and only the middle of each, 72 voxels to every side, is read and written: a sheet is read best near the middle of its cube. `--step 192` reads whole cubes, 3.4 times fewer of them.

**PHerc0846A, crushed papyrus, 7 sheets with hand-made labels (HercUeNet)**

| | default, `--step 128` | `--step 192` | 192, without Studio | RectoLift 2.6, step 128, as its author reports it |
|---|---:|---:|---:|---:|
| AUC, mean of the 7 sheets | **0.766** | 0.717 | 0.686 | 0.723 |
| average precision, mean of the 7 sheets | **0.585** | 0.541 | 0.501 | 0.548 |
| AUC, mean of 28 small tiles | 0.813 | 0.763 | 0.724 | - |
| the same, 8 voxels off the sheet on either side (lower is better) | 0.63, 0.62 | 0.60, 0.61 | 0.67, 0.64 | - |

**Read this table with two warnings.** (1) The labels of six of these seven sheets were drawn by their authors over the maps of Studio (as recorded in the catalogue of HercuLabels), and Studio is one of our two readers: this favours us, and the comparison with RectoLift, which does not use Studio, is not an even one. On the seventh sheet, near the bottom of the scroll, whose letters were drawn from the 2.4 um scan, we are close to chance (0.57). We checked it on 11 groups of its letters: our two readers stay at chance (0.51) also on the sheet as traced by its authors, while the official 2.4 um reader, on the fine scan, reaches 0.70. So there our readers miss ink that the fine scan seems to show. (2) Some of our settings were chosen on this scroll. RectoLift's figures are its author's, not run by us. RectoLift 2.6 is the strongest public tool without a mesh that we know of.

**PHerc0846B, crushed papyrus, 10 pieces that were never used to choose the step:** (drawn at random; 5 pieces had been left out before any reading, because the axis we fitted for this scroll points at the wrong face there) 0.670 at step 192, **0.704** at step 128: +0.033 with whole cubes, 95 % interval [+0.005, +0.059], better on 7 of 10. These labels too were drawn over maps of Studio; both columns of the comparison use Studio, so it affects the level more than the difference. Off the sheet 0.59 and 0.54 become 0.64 and 0.54.

**Reading only the middle costs nothing we can measure:** against whole cubes at step 128, 0.766 and 0.761 on the 7 sheets, 0.813 and 0.803 on the 28 tiles, 0.704 and 0.704 on PHerc0846B, in half the time.

The gain from Studio, +0.038 on the tiles of PHerc0846A at step 192, has a 95 % interval of [+0.004, +0.077], on labels drawn over its own maps. On PHerc0125, against two readers that have nothing to do with Studio, it adds only 0.003 (0.861 to 0.864 at step 192), while step 128 adds 0.015.

**PHerc0125, a prize scroll, default step:** correlation **0.907** with the four public readers of the figure; at step 192 it was 0.889, and 0.881 without Studio. With only the two readers that are neither in our tool nor Reader v5 (Reader v4 and Rectina m6): 0.879.
This says that the tool finds the sheet by itself and draws the same strokes. It does not say that a stroke is right, and one of the four readers is ours too.
Controls: 8 voxels off the sheet 0.33 and 0.31; the picture shifted at random, at most 0.31 in 200 tries.

**The sheets.** On 16 cubes of crushed papyrus (PHerc0846A), a point pushed off its sheet was put back within 2 voxels 90 % of the time by the fingerprint, 78 % by version 3 of the official winding surface model. On well separated sheets the official model was the better one (0.86 against 0.82 on PHerc0841).

## Run it

Python 3.10 or later (3.12 for the scans of December 2026), an NVIDIA GPU with 4 GB free. No other code to clone. Three commands:

```bash
pip install -r requirements.txt                      # for your CUDA build of torch see pytorch.org
python ink3d.py --download --weights weights         # three public weight files, 1.6 GB, checked by SHA-256
python ink3d.py --volume s3://vesuvius-challenge-open-data/PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr --umbilicus umbilicus/PHerc0846A.json --roi 12363 12619 2495 2751 5684 5940 --step 192 --out out/ink.zarr --weights weights
```

The third command reads a box of 256 voxels of crushed papyrus: 18 overlapping cubes, 9 minutes on an RTX 3060, 6 on an L4. `--roi z0 z1` takes a range of z; without `--roi` the whole volume is read.

![Two slices of the example box: the CT, and the same with the ink read by the program](figures/example.jpg)

*What the third command gives: two horizontal slices of the box, among those with the most ink. Red: ink above about one half. It follows single sheets, through papyrus where the eye hardly sees them. There are no hand labels in this picture: it shows where the ink is written, not that it is right.*

Without weights and without a GPU: `python ink3d.py --selftest` (synthetic papyrus, a minute or two) and `python test_ink3d.py`.
Both pass on Linux in a new environment with the newest versions (torch 2.16, numpy 2.5.5, numcodecs 0.18) and with old ones (torch 2.6, numpy 1.26.4, numcodecs 0.15.1).

- **Speed:** on a T4, 15 to 17 s a cube (9 s on an L4) at the default step 128 and about 30 s at `--step 192`, which needs 3.4 times fewer cubes: a region takes about 1.8 times longer at the default. `--set second=` leaves Studio out: much faster, and it reads worse (table above).
- A run that stops goes on when the same command is given again. `--keep` keeps the finished cubes, which are otherwise emptied once averaged.
- `--part 0 --parts 4` (and 1, 2, 3) splits the work over several machines. Without a shared disk, bring both folders of every machine together, `ink.zarr` and `ink.zarr.cubes`, and give the command once more without `--part`: it only averages what is still missing.
- `--volume` takes an https:// or s3:// address or a folder, with voxels of 8 to 9 um. Voxels under 7 um are refused: the networks learned on scans of about 8 to 9.6 um. For a finer scan give the level of its pyramid that has such voxels, with `--micron` and an umbilicus file in the voxels of that level (the files in `umbilicus/` are in voxels of level 0).
- Cubes that the smallest level of the scan shows as empty are left out before they are read; about 25 of them are opened all the same, to check that the level belongs to the scan. This only leaves cubes out; nothing of that level enters the reading.
- A chunk that was never written (HTTP 404) counts as empty. A chunk that is denied (403) stops the run, so that a missing piece never looks like blank papyrus.

**Output:** an OME-Zarr of uint8 on the grid of the scan. 0 = no sheet was read here, 1 to 255 = ink from 0 to 1. A second array, `confidence/`, says how surely each voxel was read, so "no ink" and "not read" stay apart.
To look at it, open `out/ink.zarr` in a viewer of OME-Zarr, for example napari with the plugin napari-ome-zarr, over the same scan, and go to the z you gave in `--roi`: outside it everything is 0. `confidence/` is opened as an array of its own.

## How it works

1. **Fingerprint.** DINOvol, the 3D network of the Vesuvius Challenge, looks at the cube and gives every point 64 numbers.
2. **Sheets.** From about 50 starting points a sheet is followed by staying where the fingerprint does not change, also where two sheets touch and the CT shows no gap. The network is not ours; this use of it is.
3. **Reading.** argus-v3 reads 17 layers along each sheet, at three depths; Studio reads 16 of them, once. Their logits are brought to one scale and averaged, half and half. The umbilicus file only says which face is the written one.
4. **Back to 3D.** The ink is written around each sheet, and overlapping cubes are averaged.

The same weights and settings are used for every scroll. Nothing from outside the cube enters, apart from the umbilicus and the average of overlapping cubes.

## Limits

- Letters come out as strokes, often broken. This helps a reader; it is not a transcription.
- Blotches that are not ink occur. Compare with the opposite face of the sheet.
- **Straight seams** can show where neighbouring cubes disagree, because their cores overlap by only 16 voxels. `--set core=96` makes them softer and slower.
- **The ink is about one sheet thick.** Where crushed sheets are closer than about 10 voxels, a stroke can show on the neighbour as well. Look at the mean of 5 layers, not at single layers.
- The written face is chosen once per cube, from the umbilicus. In folds, part of the sheets is then read from the back.
- One of the 7 labelled sheets, the one at the bottom of the scroll, is read close to chance.
- All learned weights are by others. No test on blank papyrus. No claim about text in the reserved regions.

## Credits and licences

This code: MIT ([LICENSE](LICENSE)). **The weights of Studio are CC BY-NC 4.0: not for commercial use.** Weights and training data: [WEIGHTS.md](WEIGHTS.md). Parts that keep other licences: [THIRD_PARTY.md](THIRD_PARTY.md). Umbilicus files and their sources: [umbilicus/SOURCES.md](umbilicus/SOURCES.md).

DINOvol, the CT scans and VC3D are by the Vesuvius Challenge team; argus-v3 by ruiconte, built on Reader v3 by domenicor046; Studio by Priyank Aranke; hand labels of PHerc0846A by HercUeNet; the list of the training data of argus-v3 by yupengtang.
