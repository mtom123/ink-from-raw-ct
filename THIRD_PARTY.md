# Third-party notices

The program in this folder is under the MIT License (`LICENSE`), except for the parts of `ink3d.py` named below. They are the forward passes of three public networks, written again by following the code of others, and they stay under the licences of that code. The full texts are in `LICENSES/`.

No source file of others is included. The weights are not included either: `python ink3d.py --download` takes them from the pages of their authors, under the terms written there (see `WEIGHTS.md`).

| In `ink3d.py` | follows | copyright | licence |
|---|---|---|---|
| `DinoVol`, rotary positions: `self.turns` in `__init__`, `turn` in `tokens` | `dinovol/dinovol_2/model/rope.py` of [villa](https://github.com/ScrollPrize/villa), derived from [DINOv3](https://github.com/facebookresearch/dinov3) | Copyright (c) Meta Platforms, Inc. and affiliates | [DINOv3 License Agreement](LICENSES/DINOv3-LICENSE.md) |
| `DinoVol`, the rest of `tokens`, and `head` | `dinovol/dinovol_2/model/backbone.py` and `model.py` of villa, derived from [DINOv2](https://github.com/facebookresearch/dinov2) | Copyright (c) Meta Platforms, Inc. and affiliates | [Apache License 2.0](LICENSES/Apache-2.0.txt) |
| `DinoVol`, `cnn` and the blocks of the transformer | `dinovol/dinovol_2/model/patch_encode_decode.py` and `dinov2_eva.py` of villa, adapted from [dynamic-network-architectures](https://github.com/MIC-DKFZ/dynamic-network-architectures) | Copyright 2022 Division of Medical Image Computing, German Cancer Research Center (DKFZ), Heidelberg, Germany | [Apache License 2.0](LICENSES/Apache-2.0.txt) |
| `SheetReader` | `vesuvius/src/vesuvius/models/build/` (`encoder.py`, `decoder.py`, `resblocks.py`, `simple_conv_blocks.py`) of villa, adapted from dynamic-network-architectures, and `vesuvius/src/vesuvius/ink_detection/models/hybrid_3d2d.py` | as above; Copyright (c) 2024 Vesuvius Challenge | [Apache License 2.0](LICENSES/Apache-2.0.txt); [MIT](LICENSES/MIT-villa.txt) |
| `SecondReader` | `model.py` of [Studio multi-scroll](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt) | Copyright (c) 2026 Priyank Aranke | code MIT; the weights, downloaded and not included, are CC BY-NC 4.0 |
| `channel_norm`, `normalise`, `DinoVol.normal` | `dinovol/dinovol_2/ops/channel_norm.py` and the normalisations of villa | Copyright (c) 2024 Vesuvius Challenge | [MIT](LICENSES/MIT-villa.txt) |

**What was changed.** Only the forward pass is kept, written with plain functions of torch. The rotary tables are computed once, for the 16 x 16 x 16 tokens of a crop of 128 voxels. The point head answers on an even grid of points, where its interpolation becomes a mean, a copy or an enlargement. `test_ink3d.py --villa` compares both networks with the original code.

**Acknowledgement.** This work uses DINO Materials: the rotary positions are a derivative work of DINOv3 by Meta, and are distributed under the DINOv3 License Agreement, a copy of which comes with this folder.
