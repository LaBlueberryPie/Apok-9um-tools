# Apok 9 µm tools

**From a papyrus mesh to an ink map in one command, and training labels that lie on their ink.**
For the [Vesuvius Challenge](https://scrollprize.org)'s 9 µm scans of the Herculaneum papyri.

[![Tests](https://github.com/LaBlueberryPie/Apok-9um-tools/actions/workflows/tests.yml/badge.svg)](https://github.com/LaBlueberryPie/Apok-9um-tools/actions/workflows/tests.yml)
[![Example](https://github.com/LaBlueberryPie/Apok-9um-tools/actions/workflows/example.yml/badge.svg)](https://github.com/LaBlueberryPie/Apok-9um-tools/actions/workflows/example.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-2a78d6.svg)](LICENSE)
![Python 3.12 or 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-2a78d6.svg)

![Two lines of Greek letters on one piece of papyrus, four times: the ink label, the ink map by the usual route, the nearly identical map by sheet2ink with the same reader, and a stronger map by sheet2ink with two better readers](docs/overview.png)

*A piece of papyrus 2.4 cm wide from PHerc. 841, a scroll that none of these readers was trained on. With the same
reader, `sheet2ink` gives almost the same map as the usual route. The better map at the bottom right comes from two
other public readers and from averaging four rotations. The piece was chosen because its label shows letters; two more
are in the [`sheet2ink` README](sheet2ink/README.md). The label is the organisers' ink map of the finer scan.*

| | the problem | what this does |
|---|---|---|
| [**`sheet2ink`**](sheet2ink) | The usual way to read a new mesh is to download the scan (45 to 280 GB for a whole scroll), render a surface volume along the mesh, and then run a reader on it. | Mesh in, ink map out, straight from the compressed scan in the cloud. Only the pieces that the sheet touches are downloaded: 1 GB of 96 GB for a segment of PHerc.&nbsp;841. |
| [**`label_shift`**](label_shift) | Ink labels carried from a 2.4 µm scan to the 9 µm scan by resizing lie about 10 pixels (0.1 mm) off their ink. The public training set `reader-v2-labels` has this shift in it. | One command puts such a label, or the whole public set, back on its papyrus. Measurements on the papyrus itself show that it does. |

<details>
<summary><b>The words used here</b>: mesh, surface volume, reader, ink map, ink label</summary>

A **mesh** is the traced surface of one sheet in a scan, saved as a *tifxyz* folder: three TIFF images with the x, y
and z of a grid of points. A **surface volume** is the scan resampled flat along that surface, some layers deep. A
**reader** is a neural network that marks the ink in those layers; what it writes is the **ink map**. An **ink label**
is the reference that readers are trained on and scored against, usually made from a finer scan of the same papyrus. On
these pages it is **the organisers' ink map of the finer scan**, made by a model and not drawn by hand, unless we say
otherwise.

</details>

## Quick start

Python 3.12 or 3.13. For whole segments, a graphics card: we used cards with 24 GB, and expect 8 GB to be enough.

```bash
git clone https://github.com/LaBlueberryPie/Apok-9um-tools
cd Apok-9um-tools
python -m venv .venv && . .venv/bin/activate
pip install .

bash sheet2ink/example.sh            # a public segment of PHerc. 841, from the scan to an ink map
SMALL=1 bash sheet2ink/example.sh    # or a small piece of it, if you have no graphics card
```

The map is in `sheet2ink/example/maps/`, as `ink_front.tif`. In the file ink is bright; the pictures on this page show
it dark. `ink_back.tif` beside it is the same sheet read from behind, as a check. Once installed, the whole segment
took 54 seconds, its downloads included, on a rented machine with one RTX 3090.

<details>
<summary>Without a graphics card, or on Windows</summary>

Without a graphics card, first run `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`:
it is a much smaller download. On Windows with an NVIDIA card, first install torch and torchvision as
[pytorch.org](https://pytorch.org/get-started/locally/) says, because the torch that `pip` takes there by itself does
not use the card. The example is a bash script: run it in Git Bash, where the line that activates the environment is
`. .venv/Scripts/activate`.

</details>

The example leaves the reader and the organisers' code in `sheet2ink/example/`, so your own mesh is one more command:

```bash
sheet2ink --scan <scan>.vcd3d.zarr --mesh my_segment.tifxyz --out maps \
    --weights sheet2ink/example/reader-v3.pth --villa sheet2ink/example/villa
```

## `sheet2ink`: is the map as good?

**With the same reader, almost the same map.** On the three labelled segments of PHerc. 841 the maps of the two routes
correlate at .976 to .981 and score alike against the labels: the mean area under the ROC curve (AUC; 1 is perfect, .5
is chance) is .8665 by the usual route and .8669 through `sheet2ink`. On one segment from each of five more scrolls
(PHerc. 139, 172, 814, 9B and 500P2) the maps correlate at .931 to 1.000.

**Scored against what?** The labels in that comparison are a model's ink map of the 2.4 µm scan; maps of the same kind,
of other scrolls, were part of what Reader V3 was trained on. The organisers have also published ink labels of these
three segments, which judge about a tenth of the ground. Against those the usual route scores .868 and `sheet2ink`
.862, and the readers in the table below keep their order.

**With better readers, a better map.** `--weights` takes one or more of the public readers, and `--rotations 4` reads
the sheet at 0, 90, 180 and 270 degrees and averages. The same three segments and labels, from a second run of the
readers, in which the first row came out at .865:

| reader | rotations averaged | AUC, ink map of the finer scan | AUC, organisers' ink labels |
|---|---|---|---|
| Reader V3 | 1 | .865 | .858 |
| Reader V3 | 4 | .877 | .865 |
| Argus V3, closer tiles | 4 | .891 | .874 |
| **Argus V3 + Rectina m6, through `sheet2ink`** | 4 | **.894** | **.879** |

The pair was the best of 37 choices tried on these segments (four readers alone and 33 ways of joining them), so part
of its small lead over Argus V3 alone is luck; its lead over Reader V3 is there on each of the three.
Two of the three segments are largely the same papyrus, so count them as about two. All tables, costs and limits are
in the [`sheet2ink` README](sheet2ink/README.md).

## `label_shift`: how large is the shift, and does it matter?

A label drawn on the 2.4 µm scan and simply resized to the 9 µm image lands about 7 pixels too low and 7 too far to
the right. One command puts it in its place:

```bash
# --shape: height and width of the 9 µm image
python label_shift/fix_label_shift.py --fine ink_2.4um.png --shape 3760 4900 -o ink_9um.png
```

![Papyrus of four scrolls, the 9 µm scan in cyan over the finer scan in red. Before: red and cyan fringes, correlation 0.20 to 0.32. After: almost all grey, correlation 0.73 to 0.87](label_shift/figures/before_after.jpg)

*Papyrus only, no ink and no labels: the 9 µm scan in cyan, the finer scan of the same segment in red. Where the two
agree the picture is grey. The number is their correlation. For each scroll the window shown is the middle one, by
correlation, of those measured, not the best.*

* **Measured on the papyrus**, in 239 windows on 69 segments of six scrolls: the median error falls from 10.6 pixels
  to 0.8, and the corrected place is the nearer one in every window.
* **Tested by training.** Three pairs of small readers were trained from scratch, alike in everything but the labels.
  On two scrolls neither had seen, the reader with corrected labels won in all three pairs. The gain is small: AUC
  +.013 and +.012.
* **Where it does not help.** Reader V3, already good, was fine-tuned on both sets and came out .002 lower on the
  corrected one.

**Credit.** The shift, its cause and the formula were [published first by
`evilaliv3`](https://github.com/ScrollPrize/villa/issues/2243) in October 2026, and others have since corrected and
tested labels too ([earlier work](label_shift/README.md#earlier-work)). Here you find our own measurement, our own
training test, the programs, and a command that corrects the whole public set of 70 segments, under MIT.

## Know before you use it

* `sheet2ink` is for meshes that have no surface volume yet: new ones, corrected ones, or many at once. For a single
  segment that is already published, its surface volume is the smaller download (about 0.4 GB against 1 GB).
* For a quick look with nothing to install there is [InkTab](https://github.com/pifulicaa/inktab), which reads a mesh in
  a browser tab, also straight from the compressed scan, with copies of the readers rounded to 8 bits. `sheet2ink` is
  for the command line and a graphics card: the readers' original weights, Rectina m6 or a reader of your own among
  them, and the average of several readers and rotations.
* A reader paints stroke-like marks on blank papyrus, and on the unwritten side of a sheet too. Read both sides
  (`--face both`); if the blank side shows as much as the written one, trust neither.
* The comparison with labels on a scroll that is new to the readers rests on one scroll, PHerc. 841, and on about two
  separate pieces of it. Most of it is agreement with another model's map of a finer scan, not with ink that someone
  has confirmed.
* `label_shift` is for labels carried over in the old way. The organisers' code no longer makes the shift for segments
  resampled since 28 October 2026, and a label that is already right must not be moved.

## Thanks

These tools stand on other people's work:

* the scans, meshes and ink maps of the [Vesuvius Challenge](https://scrollprize.org), the organisers' [ink-detection
  code](https://github.com/ScrollPrize/villa) (MIT), which `sheet2ink` calls to build a reader, and their
  [`vc-delta3d`](https://pypi.org/project/vc-delta3d/) (MIT), which decodes the scans;
* the readers, all MIT: [`domenicor046`](https://huggingface.co/domenicor046)'s Reader V3 and V4,
  [`ruiconte`](https://huggingface.co/ruiconte)'s Argus V3, and [`evilaliv3`](https://huggingface.co/evilaliv3)'s
  Rectina m6;
* [`reader-v2-labels`](https://huggingface.co/datasets/domenicor046/reader-v2-labels) (MIT), also by `domenicor046`:
  the open training set that made these measurements possible. The corrected copy:
  [`reader-v2-labels-in-place`](https://huggingface.co/datasets/Humbleapplepie/reader-v2-labels-in-place) (MIT).

## Licence

Code, texts, tables and drawings: [MIT](LICENSE).

The pictures made from the scans (`docs/overview.png`, `label_shift/figures/before_after.jpg`, and `readers.png` and
`five_scrolls.png` in `sheet2ink/figures/`) are adapted from the open data of the Vesuvius Challenge: cut, coloured,
and read with the readers named beside them. They stay under that data's licence, [CC BY-NC
4.0](https://creativecommons.org/licenses/by-nc/4.0/): credit the Vesuvius Challenge, no commercial use.

To cite these tools, use [CITATION.cff](CITATION.cff). To report a fault or improve them, see
[CONTRIBUTING.md](CONTRIBUTING.md).
