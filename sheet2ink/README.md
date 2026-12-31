# sheet2ink: from a mesh to an ink map, straight from the compressed scan

The usual way to read a mesh on a 9 µm scan has three steps: download the scan (45 to 280 GB for a whole scroll),
render a surface volume along the mesh, and run the reader on it. `sheet2ink` does it in one. It works out which
64-voxel chunks of the scan the sheet touches, downloads only those, samples 17 layers on the graphics card and runs
the reader on them there. No surface volume is written to disk.

![Three pieces of papyrus with Greek letters, each shown four times: the ink label, Reader V3 by the usual route, Reader V3 through sheet2ink, and two better readers through sheet2ink. The second and third columns look almost alike](figures/readers.png)

*Three pieces of PHerc. 841, a scroll that none of these readers was trained on: the label, Reader V3 on the published
surface volume, Reader V3 through `sheet2ink`, and Argus V3 + Rectina m6 through `sheet2ink`, averaged over four
rotations. What improves in the last column comes from those readers and rotations, not from the route. The pieces
were chosen because their labels show letters, not at random. The label is the organisers' ink map of the finer scan.*

**On this page:** [use](#use) · [is it the same map?](#is-it-the-same-map) · [cost](#what-it-costs) ·
[which settings help](#which-settings-help) · [limits](#limits)

## Use

Python 3.12 or 3.13. Use a graphics card for whole segments: we used cards with 24 GB, and expect 8 GB to be enough.
Without one it works too, slowly. For Windows, or without a graphics card, see the notes under the main page's
[Quick start](../README.md#quick-start).

```bash
pip install .                    # in the repository's main folder: gives the command `sheet2ink`

bash sheet2ink/example.sh            # a public segment of PHerc. 841; fetches all it needs
SMALL=1 bash sheet2ink/example.sh    # or a 9 x 9 mm piece, without a graphics card
```

The example leaves Reader V3 and the organisers' code in `sheet2ink/example/`, so the next mesh is one command:

```bash
sheet2ink \
    --scan PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr \
    --mesh my_segment.tifxyz \
    --weights sheet2ink/example/reader-v3.pth \
    --villa sheet2ink/example/villa \
    --out maps
```

**In:** a tifxyz mesh, that is a folder with `x.tif`, `y.tif`, `z.tif` and `meta.json`, whose coordinates are voxels
of **the scan you name**. A mesh traced on another scan of the scroll has to be carried over first.

**Out**, in `maps/<mesh>/`: `ink_front.tif` (0 is no ink, 255 is certain ink, so ink is bright) and `mask.tif` (255
where there is papyrus); with `--face both` also `ink_back.tif`. One pixel is one voxel, and the maps have the size of
the surface volume the organisers would publish for that mesh and lie on it pixel for pixel.

| option | what it does |
|---|---|
| `--scan` | the scan: its key in the open data, or a full address |
| `--mesh A B ...` | one or more tifxyz folders |
| `--weights A B ...` | one reader, or several whose maps are averaged |
| `--villa` | a checkout of the organisers' repository, `ScrollPrize/villa`, at `47a9c37` |
| `--face front`, `back`, `both` | which side of the sheet to read. Front is the side that the published surface volumes show; if your mesh faces the other way, the writing is on the back |
| `--rotations 1`, `2`, `4` | rotate the sheet by quarter turns, read each, and average the maps |
| `--step 96` | pixels between tiles (default 192, half a tile); smaller is slower and smoother |
| `--layers` | also write the 17 layers, as `layers.tif` |
| `--whole-shards` | keep whole scan files in `--cache`; for many meshes of one scroll |
| `--batch 1` | tiles read at once (default 8); fewer need less memory |

`--villa` needs that version: the readers were trained with it, and it runs on Python 3.12 and 3.13. The current one
has moved the code and asks for Python 3.14. `example.sh` makes the checkout for you.

The readers, all MIT and on Hugging Face: [Reader V3](https://huggingface.co/domenicor046/reader-v3) and
[V4](https://huggingface.co/domenicor046/reader-v4), [Argus V3](https://huggingface.co/ruiconte/argus-v3),
[Rectina m6](https://huggingface.co/evilaliv3/rectina/tree/main/m6).

## Is it the same map?

The test uses the three public segments of PHerc. 841. "Usual" is Reader V3 on the organisers' published 9 µm surface
volumes. Both routes read once, with tiles every 192 pixels, and are scored against labels put in place with
[`label_shift`](../label_shift).

**The labels are a model's.** They are the organisers' ink map of the 2.4 µm scan of the same segments
(`new_canon_autoresearch_recipe` in the file's name): ink from 128 of 255 up, blank up to 64, the rest not judged. Maps
of this kind, of other scrolls, were part of what Reader V3 was trained on. So a score here says how well a reader
finds on the 9 µm scan what another model finds on the finer one.


| segment | correlation of the two maps | AUC, usual | AUC, `sheet2ink` | AUC, its back face |
|---|---|---|---|---|
| `20260220213127` | .976 | .8766 | .8766 | .572 |
| `20260220214732` | .979 | .8739 | .8751 | .530 |
| `20260221022814` | .981 | .8490 | .8491 | .510 |

The first two segments are largely the same papyrus, traced twice: about nine tenths of either lies on the other. So
the table holds about two independent pieces, not three.

**Against the organisers' ink labels.** The same segments also have published ink labels (`ink-labels/`, 18 September
2026; how they were drawn is not stated there). They judge about a tenth of the ground above, with more ink in it (22 to
33 pixels in 100, against 13 to 16), and say the same as the ink map on 85 to 94 in 100 of the pixels that both judge.
The same maps of the readers, scored against them:

| segment | AUC, usual | AUC, `sheet2ink` | AUC, its back face |
|---|---|---|---|
| `20260220213127` | .915 | .916 | .536 |
| `20260220214732` | .834 | .824 | .541 |
| `20260221022814` | .854 | .847 | .550 |

The mean is .868 against .862: here `sheet2ink` is lower by .0055 (95% range -.0124 to .0000).

* **The reader is the organisers'.** Given the same published layers of segment `20260221022814`, `sheet2ink`'s reader
  and `koine_machines.inference.infer` differ by at most 1 grey level of 255 (rounding).
* **It reads faster.** This is the reading step alone, on the same layers from a local zarr: segment `20260220213127`,
  Reader V3, one RTX 3090. The organisers' program took 66 s with its default settings and 28 s at the quickest
  setting tried (8 tiles at a time, 16 workers, and `--no-compile`, which skips PyTorch's compile step). `sheet2ink`
  took 11 s, 8 tiles at a time. The maps differ by at most 1 grey level. This is one segment on one card; on a larger
  one the compile step would pay off more.
* **The layers lie where they should.** On nine blocks the rendered layers match the published ones best within 0.12
  px of where the tool puts them (correlation .94 to .95; the published volumes come from the uncompressed scan).

### On five more scrolls

One segment each of the five other scrolls of the public label set
[`reader-v2-labels`](https://huggingface.co/datasets/domenicor046/reader-v2-labels) (by `domenicor046`, MIT) whose
published 9 µm surface volumes come from a scan that is also there in the compressed format (PHerc. 343P's does not):
the middle one by name, and in it the window of 1,024 pixels with the most ink among those at least half labelled. The
segment was fixed beforehand. The rule for the window was changed once, after a first try on PHerc. 139 fell on blank
papyrus and before any figure below was seen. All five are shown.

![One window on each of five scrolls: the ink label, Reader V3 on the published surface volume, and Reader V3 through sheet2ink. The last two look almost alike](figures/five_scrolls.png)

*Reader V3, read once. Dark is ink; white in the maps is where the mesh has no papyrus; grey in the labels is not
labelled. The point is that the two lower rows match, not that every scroll reads well: on PHerc. 9B and 500P2 this
reader sees little by either route.*

| scroll | segment | middle layer, correlation | ink map, correlation | AUC, usual | AUC, `sheet2ink` | downloaded |
|---|---|---|---|---|---|---|
| PHerc.&nbsp;139 | `20260127000000` | .952 | .967 | .836 | .852 | 100 MB |
| PHerc.&nbsp;814 | `20250925222237` | .948 | .989 | .925 | .927 | 75 MB |
| PHerc.&nbsp;9B | `20250919125605` | 1.000 | .994 | .760 | .760 | 147 MB |
| PHerc.&nbsp;500P2 | `20250611161415` | .940 | .931 | .721 | .721 | 125 MB |
| PHerc.&nbsp;172 | `20250926113336` | 1.000 | 1.000 | .983 | .983 | 137 MB |

On all five the rendered layer fits the published one best with no shift at all, out of 49 shifts of up to 3 pixels.
Reader V3 was trained on these scrolls, so the AUC here says that the two routes agree, not how well the reader reads
something new. For that see PHerc. 841 above.

## What it costs

Both faces, read once, on an RTX 4090 that was training a network at the same time:

| segment | papyrus in the map | downloaded | download and render | read both faces |
|---|---|---|---|---|
| `20260220213127` | 14.5 million px | 1,072 MB | 17 s | 11 s |
| `20260220214732` | 14.6 million px | 1,079 MB | 16 s | 11 s |
| `20260221022814` | 13.8 million px | 1,004 MB | 15 s | 10 s |

At full resolution the compressed scan of this scroll is 96 GB.

`example.sh` was also tried from nothing, on a rented Linux machine that had never held any of it (Python 3.12, torch
2.16, one RTX 3090): 54 s with all its downloads.

## Which settings help

These are means over the same three segments, scored against the ink map of the finer scan in its place, with tiles 192
pixels apart unless the row says otherwise; the last column is scored against the organisers' ink labels. All rows but
the last were read from the published layers, in a separate run whose maps were kept at half size; there Reader V3 read
once scores .865, against .8665 in the run above (.858 against .868 on the ink labels). The last row was scored at full
size (at half size it is the same).

| readers | rotations | AUC | average precision | best F1 | AUC, ink labels |
|---|---|---|---|---|---|
| Reader V3 | 1 | .865 | .682 | .624 | .858 |
| Reader V3 | 4 | .877 | .705 | .638 | .865 |
| Reader V3, tiles every 96 | 4 | .879 | .707 | .639 | .865 |
| Reader V4, tiles every 96 | 4 | .872 | .658 | .603 | .857 |
| Rectina m6, tiles every 96 | 4 | .888 | .717 | .646 | .877 |
| Argus V3, tiles every 96 | 4 | .891 | .726 | .653 | .874 |
| Argus V3 + Rectina m6 (mean) | 1 | .889 | .724 | .654 | .880 |
| **Argus V3 + Rectina m6 (mean), tiles every 96** | 4 | **.894** | **.731** | **.658** | **.879** |
| **the same two through `sheet2ink`, tiles every 192** | 4 | **.894** | **.731** | **.659** | **.879** |

The last row is the setting we would use. On the busy RTX 4090 it took about a minute a segment for one face, 45 s of
it reading (the command below reads both faces):

```bash
curl -Lo argus-v3.pth https://huggingface.co/ruiconte/argus-v3/resolve/main/argus-v3.pth
curl -Lo rectina-m6.pth https://huggingface.co/evilaliv3/rectina/resolve/main/m6/ckpt_020000.pth
bash sheet2ink/example.sh --weights "$PWD/argus-v3.pth" "$PWD/rectina-m6.pth" --rotations 4
```

At equal effort the pair gains .024 when the sheet is read once (.889 against .865) and .015 at four rotations (.894
against .879); against the ink labels, .022 and .014. There four rotations do not help the pair. Closer tiles hardly
help. The four readers alone and all 33 ways of joining them by mean, rank or
maximum were tried, so this pair's lead over its neighbours is partly luck. Its lead over Reader V3 alone is there on
each of the three segments, two of which are largely the same papyrus. All of this is one scroll.

## Limits

* Scans in the organisers' `vcd3d` format only (zarr v3, 1024-voxel shards of 64-voxel chunks).
* Readers with a flat output and the `tifxyz_robust` scaling: Reader V3, Reader V4, Argus V3 and Rectina m6 were
  tried.
* A reader paints stroke-like marks on blank papyrus and on the wrong side too. Look at both faces before believing
  one.
* For a single published segment, its surface volume is the smaller download (about 0.4 GB against 1 GB). The gain is
  for meshes that have none: new ones, corrected ones, or many at once (`--whole-shards`).
* A reader's weights are loaded with PyTorch, which can run code from the file. Use weights from people you trust.
* Not the first of its kind: [InkTab](https://github.com/pifulicaa/inktab) (MIT) reads a mesh straight from the
  compressed scan in a browser tab, with nothing to install. It also reads Reader V5, and can average several depths,
  which helps on a mesh that lies off its sheet; `sheet2ink` does neither. It uses copies of the readers rounded to 8
  bits, and by its own figures its maps correlate with published ones at .889 to .969 on nine scrolls. `sheet2ink` runs
  the original weights, takes Rectina m6 and readers of your own in the same format, averages readers and rotations,
  and runs from the command line. The organisers' package reads scans directly for its 3D models. We have not compared
  speeds with either.

## Tests

`pip install pytest`, then `python -m pytest` in this folder; nothing is downloaded. They check where every pixel lies
on a made-up tilted sheet, that no chunk is forgotten, that blocks fit together, that merged requests bring the right
chunks, that a download cut off on the way is asked for again and one that fails stops the program, and that the
scaling is the organisers'. The
[Example](https://github.com/LaBlueberryPie/Apok-9um-tools/actions/workflows/example.yml) workflow also runs the small
piece from nothing, downloads and all, whenever this folder changes.

Licence: [MIT](../LICENSE); the pictures of papyrus and ink are [CC BY-NC 4.0](../README.md#licence).
