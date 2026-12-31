# label_shift: put ink labels back on their papyrus

Ink labels for the 9 µm scans are often made from a finer scan of the same papyrus: a segment's ink map is made on the
fine scan, then resized to the size of the segment's 9 µm image. (The flat image of a segment is called its *canvas*
below; each scan has its own.) **That puts the label about 7 pixels too low and 7 too far to the right, 10 pixels (0.1
mm) in all**, and the public training set `reader-v2-labels` has this shift in it. The programs here put it right.

> **Found first by `evilaliv3`.** The shift, its cause and the formula were published on 22 October 2026, in
> [villa issue 2243](https://github.com/ScrollPrize/villa/issues/2243), with a check of 58 segments' meshes and a first
> measurement on the papyrus of one segment. We came to it on our own, later. What you find here: our own measurement
> on the papyrus of 69 segments of six scrolls, our own paired training test, and one command that corrects the whole
> public set of 70 segments, under MIT. Others have since measured and tested too: see [earlier work](#earlier-work).

![Papyrus of four scrolls, the 9 µm scan in cyan over the finer scan in red. Before: red and cyan fringes, correlation 0.20 to 0.32. After: almost all grey, correlation 0.73 to 0.87](figures/before_after.jpg)

*The 9 µm scan in cyan, the finer scan of the same segment in red; where the two agree the picture is grey. The number
is their correlation. For each scroll the window shown is the middle one, by correlation, of those measured, not the
best.*

**On this page:** [use](#use) · [correct the public set](#the-public-training-set-in-one-command) ·
[where the error comes from](#where-the-error-comes-from) · [how we know](#how-we-know) ·
[does it help training?](#does-it-help-training) · [earlier work](#earlier-work)

## Use

> **Only for segments whose mesh was resampled before 28 October 2026.** Since then the organisers' code no longer
> makes this shift, and moving a label that is already right would spoil it. `measure_offset.py` measures the shift of
> any segment, and `check_meshes.py` shows how its mesh was made.

Each program is one file; the first needs only numpy and Pillow. Python 3.12 or 3.13. Run them in this folder.

```bash
pip install numpy pillow

# drawn on the finer scan -> the 9 µm canvas (--shape: its height and width)
python fix_label_shift.py --fine w033_ink_2.4um.png --shape 3760 4900 -o w033_ink_9um.png

# already resized by shape -> moved to its place (--ratio: fine size / coarse size)
python fix_label_shift.py --coarse w033_resized.png --ratio 3.899 3.898 -o w033_ink_9um.png
```

In your own code:

```python
from fix_label_shift import from_coarse, from_fine

ink_9um = from_fine(ink_fine, (height, width))
```

Move supervision masks the same way as the ink, or the loss will judge the wrong pixels.

### The public training set, in one command

[`reader-v2-labels`](https://huggingface.co/datasets/domenicor046/reader-v2-labels) (MIT), made by `domenicor046` from
the organisers' ink maps, is the public set Reader V2 was trained on, and part of what Reader V3 was trained on. Its
66 segments of PHerc. 9B, 139, 343P, 500P2 and 814 carry the shift; the four of PHerc. 172 were drawn on the scan they
are read on and do not.

```bash
pip install numpy pillow zarr huggingface_hub
hf download domenicor046/reader-v2-labels reader-v2-dense-native-labels.tar --repo-type dataset --local-dir .
tar -xf reader-v2-dense-native-labels.tar
python fix_reader_v2_labels.py reader-v2-labels reader-v2-labels-fixed
```

The second folder has the same layout, so a training configuration picks it up by changing one path.

The result is also ready to download, 47 MB instead of 1.1 GB:
[`reader-v2-labels-in-place`](https://huggingface.co/datasets/Humbleapplepie/reader-v2-labels-in-place) (MIT).

Checked against labels remade from the organisers' own fine ink maps, one segment per scroll (overlap of the ink,
Dice; 1 is the same):

| scroll | published set against labels resized by shape | corrected set against labels placed by the formula | published set against labels placed by the formula |
|---|---|---|---|
| PHerc.&nbsp;139 | .992 | .989 | .88 |
| PHerc.&nbsp;814 | .987 | .981 | .82 |
| PHerc.&nbsp;343P | .991 | .986 | .83 |
| PHerc.&nbsp;500P2 | .914 | .906 | .69 |
| PHerc.&nbsp;9B | .996 | .991 | .81 |

The first column shows how the set was made, the second that the correction arrives where it should, the third what
the shift costs. The remaking itself is not perfect (.914 on PHerc. 500P2), so the cost is the difference between the
first and the third column: on these five segments, 11 to 22 in 100 marked pixels lie beside their ink.

### Who is affected

Anyone who carries a label or an ink map between two published canvases by resizing. It matters wherever position
does: 3D ink labels, thin strokes, and any score that compares a map with a label pixel by pixel. A reader scored
against a displaced label looks worse than it is.

## Where the error comes from

![Diagram: both canvases start at the first node of their mesh, but the coarse mesh's first node lies 7.4 pixels further along the papyrus, so a stroke resized by shape lands 7.4 pixels too far](figures/why.svg)

A segment has one mesh (tifxyz) for each scan. The meshes of the coarser scans were made from the finer ones by
`vc_transform_geom`, which until 28 October 2026 resized the grid of points **as an image is resized, by cell
centres**: node `i` of the coarse mesh lies on node `(i + 1/2) R - 1/2` of the fine one, where `R` is the ratio of the
grids' sizes. The surface volumes are then drawn **from the first node**: node `i` lies `20 i` pixels from the
canvas's edge, on both canvases. The two conventions do not fit together: half a mesh cell, 10 of its 20 pixels, is
left over on each canvas. With `r` = fine size / coarse size on an axis, and positions counted in pixels from the
canvas's edge:

    coarse = (fine + 10) / r - 10

A resize by shape uses `coarse = fine / r` and is off by `10 - 10 / r`: 7.4 pixels on each axis at r = 3.9, 10.5 along
the diagonal. The organisers' code no longer resamples this way (villa pull request #2358), but the meshes, surface
volumes and labels published before still carry the shift.

Both halves can be checked without any ink or reader:

* `check_meshes.py` compares the published meshes themselves: 135 pairs, on 69 segments of six scrolls, whose meshes
  differ in density. If the grid was resized by cell centres, coarse node `i` lies on fine node `(i + 1/2) R - 1/2`;
  if from corner to corner, on node `i R`. In all 135 pairs the first is the nearer: the two places are 4 to 35 µm
  apart (median 13), which is what the registration of the scans leaves, against 31 to 120 µm for the second.
* Rendering the three segments of PHerc. 841 ourselves with node 0 at the canvas's edge gives back the published
  layers: correlation .94 to .95 on nine blocks, and moving the mesh to either side only makes it worse (best place
  within 0.12 px, 18 tries). Rendering with node 0 half a cell in does not give them back (correlation .28).

## How we know

`measure_offset.py` compares the papyrus of the two scans themselves, with no ink and no reader: 239 windows on 69
segments of six scrolls, all public data: up to four windows of 256 pixels a segment, drawn by lot among those where
the label has ink and the papyrus is mostly whole. Every segment's result is in [`offsets.csv`](offsets.csv).

![Six plots, one for each scroll: the measured shifts gather around the value of the formula, about 7 pixels down and 7 across, and far from zero](figures/offsets.svg)

| scroll | windows | measured shift, down and across (px) | the formula says (px) | error before (px) | error after (px) |
|---|---|---|---|---|---|
| PHerc.&nbsp;139 | 76 | 7.9, 7.6 | 7.4, 7.4 | 10.6 | 0.8 |
| PHerc.&nbsp;500P2 | 63 | 7.6, 7.7 | 7.6, 7.6 | 10.6 | 0.7 |
| PHerc.&nbsp;9B | 47 | 5.9, 7.2 | 7.2, 7.2 | 9.2 | 1.4 |
| PHerc.&nbsp;343P | 23 | 7.0, 6.9 | 7.4, 7.4 | 9.9 | 0.8 |
| PHerc.&nbsp;814 | 21 | 8.3, 6.7 | 7.4, 7.4 | 10.8 | 1.5 |
| PHerc.&nbsp;841 | 9 | 5.9, 7.6 | 7.4, 7.4 | 10.0 | 1.5 |

Shifts are means, errors are medians over the windows. The formula came nearer in all 239 windows (median error 10.6
px before, 0.8 px after; 95% are under 2.9 px after). What remains is the registration between the two scans, and
`measure_offset.py` measures that too:

```bash
pip install numpy scipy numcodecs tifffile
S=PHerc0841/segments/20260221022814-auto_grown_20260220174252405
B=https://vesuvius-challenge-open-data.s3.amazonaws.com/$S/surface-volumes
python measure_offset.py $B/9.366um-1.2m-113keV-volume-20250821151531.zarr \
    $B/2.403um-0.22m-77keV-volume-20260319124803.zarr --um 9.366 2.403
python check_meshes.py $S
```

The first prints the shift in four windows of this segment beside what the formula says, the second how its two meshes
fit. Neither downloads more than it needs; both are done in about half a minute.

## Does it help training?

**From scratch, yes, a little.** Six small readers were trained (Reader V3's own network, input and loss; 12,000 steps
each): three on the labels as published, three on the same labels moved by the formula. Everything else was the same
in each pair: initial weights, windows, rotations, noise. They were trained on PHerc. 139, 500P2, 9B and 343P and
scored on two scrolls they had not seen, against labels placed by the shift measured on the papyrus, not by the
formula. Those labels are, like the ones they learned from, the organisers' ink maps of the finer scans, made by a
model. The criteria were written down before the first reader was trained, and the test was scored once. Two pairs
were planned; the third was added while the first reader was training, before anything was scored.

| scored on | labels as published, AUC | labels corrected, AUC | difference (95% range) | pairs in favour |
|---|---|---|---|---|
| PHerc.&nbsp;841, 128 windows | .703 | .715 | +.013 (+.006 to +.020) | 3 of 3 |
| PHerc.&nbsp;814, 260 windows | .586 | .597 | +.012 (+.006 to +.017) | 3 of 3 |

Differences were taken before rounding. The range is 95 in 100 draws of the windows, drawn again with replacement.

The gain stays when every reader is first allowed the one shift that suits it best (+.014 and +.012), so it is not
only that the map lies better: the reader is better. The gain is small, and these readers were trained briefly: Reader
V3 itself reaches .853 on the same windows of PHerc. 841. How much a reader trained for as long as Reader V3 would
gain was not measured.

The organisers have also published ink labels of PHerc. 841. They judge ground in only 19 of the 128 windows, and there
the difference is +.009 with a range of -.015 to +.031, two pairs of three in favour: too little to settle it.

**For a reader that is already good, no.** Reader V3 itself, fine-tuned for 8,000 steps, read PHerc. 841 slightly
worse on the corrected labels than on the published ones (two copies each: AUC .8714 against .8737; -.002, range -.004
to -.001). An earlier, shorter fine-tuning of 400 steps had shown no difference.

So use correct labels to know what a score means, and when you train from scratch, but do not expect a better Reader
V3 from them.

## Earlier work

* `evilaliv3`, the maker of Rectina, published the shift, its cause, the formula, the check of 58 segments' meshes and
  a first measurement on papyrus in [villa issue 2243](https://github.com/ScrollPrize/villa/issues/2243) on 22
  October 2026. On 28 December they added [corrected labels of 59
  segments](https://huggingface.co/datasets/evilaliv3/vesuvius-supervised-labels) (CC BY-NC 4.0) and an article that,
  by its card, measures 87 training segments. We have neither read the article nor compared our labels with theirs.
* `vincentl065` also noted, on the card of their [ink
  labels](https://huggingface.co/datasets/vincentl065/herculaneum-ink-labels) (CC BY-NC 4.0), that the `reader-v2-labels`
  of PHerc. 139 lie about 6 to 7 pixels off a map from a finer scan and off Reader V3, on 13 of 14 segments.
* [OneSheet](https://github.com/praysimanjuntak/onesheet) put 46 training masks back in place, and tested
  `evilaliv3`'s labels by training two released readers a little further: the corrected labels won all 24 comparisons
  in average precision, because the ink then lies in its place; both kinds read worse than the released readers.
* [ink9um-training](https://github.com/mohamedfreeg/ink9um-training) trained readers on labels as published and as
  corrected and found +.008 and +.006 in average precision, which by its own rule shows no difference.
* The organisers' `vesuvius.tifxyz_label_transfer` maps labels through the meshes and can measure a constant canvas
  offset case by case, to be passed on by hand (`--label-canvas-offset`). If you have the meshes of both scans, use it.

## The files

| file | what it does | needs |
|---|---|---|
| `fix_label_shift.py` | puts one label in its place | numpy, Pillow |
| `fix_reader_v2_labels.py` | corrects the whole public set | the same, zarr |
| `measure_offset.py` | measures the shift of any segment on its papyrus | numpy, scipy, numcodecs |
| `check_meshes.py` | shows on the published meshes how they were resampled | numpy, scipy, tifffile |
| `offsets.csv` | the measured shift of 69 segments | |
| `ratios.csv` | the canvas ratios of the 66 segments of the public set that carry the shift | |

Tests: `pip install pytest zarr`, then `python -m pytest` in this folder. A label drawn on the finer scan lands on its
papyrus, one already resized is put right, resizing by shape alone shows the fault, a made-up set is corrected where it
should be and nowhere else, and a refused download stops the measurement instead of passing for blank papyrus.

Licence: [MIT](../LICENSE); the pictures of papyrus are [CC BY-NC 4.0](../README.md#licence).
