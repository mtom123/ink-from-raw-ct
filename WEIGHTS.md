# Weights, training data and licences

We trained and changed no weights. The program loads three public files, downloads them from the pages of their authors (`python ink3d.py --download`) and refuses them if the SHA-256 differs.

| Part | File | Source | SHA-256 | Licence as declared |
|---|---|---|---|---|
| Fingerprint of the sheets: DINOvol | `teacher_305k.pt` | Hugging Face `scrollprize/dinovol_ps8_9.6um_101626` | `875306424046f69ac2767b1447ea99f9dbc6a9c7d28147d8a03ce0346e00dd77` | **none on its page**; named as allowed in the prize rules |
| First reader: argus-v3 | `argus-v3.pth` | Hugging Face `ruiconte/argus-v3` | `2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3` | MIT |
| Second reader: Studio multi-scroll | `studio-ema.safetensors` (published as `studio-multiscroll-cpt-20261023-ema.safetensors`) | GitHub release `studio-multiscroll-cpt-20261023` of `priyankaranke/vesuvius-studio-multiscroll-cpt` | `ec1f239a9764a6f5d5ed8ec5c217db07cc6c524ededa2467adbc4afd0c0606f5` | **CC BY-NC 4.0**, code MIT |

## Training data

According to what the authors publish, **none of the 13 prize scrolls was used to train the two ink readers**.

### argus-v3 (ruiconte)

Four fine-tunes of Reader v3, averaged. Data: PHerc0009B, PHerc0139, PHerc0172, PHerc0343P, PHerc0500P2, PHerc0814, PHerc1667 and PHerc. Paris 4.
Every volume and region, with coordinates, was compiled by **yupengtang** from what the authors published: [TRAINING_DATA.md](https://github.com/yupengtang/vesuvius-3d-ink/blob/main/TRAINING_DATA.md) and [training_regions.csv](https://github.com/yupengtang/vesuvius-3d-ink/blob/main/training_regions.csv) (MIT, Copyright (c) 2026 Yupeng Tang).

### Studio multi-scroll (Priyank Aranke)

- **Start:** Studio, epoch 9 (`paranke/vesuvius-814-841-9b-resunet-studio-20260926`), trained on labels of PHerc0814, PHerc0841 and PHerc0009B.
- **Continued** for 30,000 updates on twelve other groups: the Expanded9 corpus (`paranke/vesuvius-expanded9-training-data`: PHerc. Paris 4, PHerc0172, PHerc0139, PHerc1667, fragments 1, 2, 3, 5 and 6, PHerc0500P2, PHercMAN5) and the labels of Reader v2 (`domenicor046/reader-v2-labels`, MIT: PHerc0139, PHerc0500P2, PHerc0343P, PHerc0172). The rows and their weights are listed in `records/mixture.json` of the model.
- **PHerc0211, a prize scroll, was used by its author only to measure the finished model**, on nine labelled segments; the author states that no pixel of it was used for training.
- **The weak point:** the author of the labels of PHerc0814, PHerc0841 and PHerc0009B says that one of the models that helped to make them, PS48 of the organisers, has training data that are not published.

PHerc0841 was therefore seen in training, and we report no reading score on it (the README gives one number about finding its sheets, which uses no ink).

### DINOvol (Vesuvius Challenge)

The official checkpoint, as it is. Its configuration lists the volume of PHerc0841, with published meshes and ink labels switched on.

## What we chose ourselves

Settings (all in `CFG` of `ink3d.py`, the same for every scroll) were compared on public hand labels of PHerc0846A, PHerc0846B, PHerc0841 and the open cells of PHerc1447. None of these labels lies in a reserved third. The scale between the two readers was measured on PHerc0846B. No weight was fitted.

## Licences of the code

- Our code: MIT ([LICENSE](LICENSE)), except the parts named in [THIRD_PARTY.md](THIRD_PARTY.md).
- `ink3d.py` rewrites the forward pass of the three networks, following [ScrollPrize/villa](https://github.com/ScrollPrize/villa) for DINOvol and argus-v3, and the author's `model.py` for Studio. What was rewritten from DINOv2, DINOv3 and dynamic-network-architectures keeps the terms of those projects; the full texts are in [LICENSES/](LICENSES).
- Umbilicus files: MIT or CC BY-NC 4.0, file by file, in [umbilicus/SOURCES.md](umbilicus/SOURCES.md).
- CT scans: Vesuvius Challenge open data, under its data terms.
