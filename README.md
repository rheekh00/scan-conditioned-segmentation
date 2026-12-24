# Scan-Conditioned 3D U-Net for Brain Segmentation

This 3D U-Net segments brain structures from a single CT or MRI scan. I added **ScanMod** (scan-conditioned modulation) to adjust each block’s feature channels using context from the full volume.

![Axial CT, CT prediction, T1w+Gd MRI, and MRI prediction, from left to right. Both overlays show cortex, white matter, lateral ventricles, thalamus, caudate, and putamen.](figures/ct-mri-segmentation.png)

**CT** (left pair) and **T1w+Gd MRI** (right pair) from the same subject. Each volume was segmented independently with the same checkpoint. [Full resolution](figures/ct-mri-segmentation.png)

Adapted from [SynthRAD2023](https://doi.org/10.5281/zenodo.7260705) Task 1 Brain, case `1BB003` ([Thummerer et al., 2023](https://doi.org/10.1002/mp.16529), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).

## Why I tested BatchNorm in SynthSeg

When I ran [SynthSeg 2.0](https://pubmed.ncbi.nlm.nih.gov/36857946/) in sliding windows, it labeled large parts of the brain as background on some head CT scans.

To test the effect of batch normalization (BN) at inference, I replaced the stored channel means and variances with values computed from each patch. Within each preprocessing condition, I kept the released weights and the 160³-voxel patches fixed.

I measured **mean whole-brain Dice for SynthSeg 2.0** on the same 51 head CT and CT angiography cases drawn from all three [TotalSegmentator](https://doi.org/10.5281/zenodo.10047292) splits ([Wasserthal et al., 2023](https://doi.org/10.1148/ryai.230024)).

| CT input | Stored statistics | Per-patch statistics |
|---|---:|---:|
| No fixed HU window | 0.119 | 0.625 |
| Clipped to 0–80 HU | 0.508 | 0.657 |

Without a fixed HU window, per-patch statistics recovered more brain tissue but also increased false positives. The Dice gap narrowed with [SynthSeg’s recommended 0–80 HU window](https://surfer.nmr.mgh.harvard.edu/fswiki/SynthSeg).

## Adding ScanMod to a 3D U-Net

Recomputing BN statistics can change a channel’s scale and shift every time the window moves. I wanted the model to adapt to differences in contrast between scans while keeping those adjustments consistent across patches.

I kept the pretrained BN means and variances fixed during training and inference. Each U-Net block applies ScanMod immediately after BN. A separate encoder reads the full volume once, and each block uses that encoding to predict channel scales, shifts and mixing coefficients shared across all patches in the scan.

For training, I rendered each anatomical label map twice with different tissue contrasts. I computed a soft Dice loss for each view against the shared label map and averaged the two losses.

### Compact PyTorch implementation

The diagrams below show the reference implementation. Its BatchNorm layers keep the default running means of zero and variances of one while learning a scale and bias.

![One scan encoder conditions five U-Net blocks across all patches. Both skips branch before BatchNorm.](figures/architecture.svg)

**(a)** The [scan encoder](scanseg/model.py#L109) summarizes intensity and absolute differences along three axes in an eight-dimensional vector. Five linear heads turn it into one set of coefficients per U-Net block.

**(b)** The [patch network](scanseg/model.py#L124) reuses those coefficients for every patch in the volume. Both skip connections carry encoder features directly to the decoder, bypassing normalization and modulation.

![ScanMod follows BatchNorm in each U-Net block. An affine transform and a gated rank-two update act on the normalized features in parallel.](figures/conditioning.svg)

Panel (b) shows ScanMod in `mix` mode. One branch scales and shifts each normalized channel. The other mixes channels through two learned directions gated by the scan code. The block adds the two outputs. [Equations and initialization](docs/method.md#separate-the-normalization-reference-from-adaptation)

## Run the PyTorch example

The example runs on CPU with synthetic inputs. The trained checkpoint, source volumes and SynthSeg evaluation scripts are not included.

From the repository root, use Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
python example.py
python -m unittest discover -s tests -v
```

The [example](example.py) averages two [soft Dice losses](scanseg/paired.py#L9) over the same annotated voxels in a [synthetic pair](scanseg/synthesis.py#L87). It then holds the patches from view A fixed and swaps their conditioning coefficients for those from view B.

At initialization, the conditioning heads output zeros, so the swap leaves the logits unchanged. After one Adam step, the script reports the largest logit change and the gradient norms for the heads, scan encoder and mixing bases. The [initialization test](tests/test_initialization.py) checks when each path starts receiving gradients.

## Same patch, different surroundings

I kept the left half of a synthetic cube at intensity 0.5 and changed the right half from 0.2 to 0.8. Only the left half reached the patch network. With the patch fixed, any change in the output had to come through the whole-scan encoder.

The [controlled test](tests/test_model.py#L34) uses hand-set weights to route one summary channel to the last block. The table reports the mean change in the class 0 logit as the right half gets brighter.

| Channel transform | At initialization | With test weights |
|---|---:|---:|
| `none` · no extra transform | 0 | 0 |
| `common` · same transform for all scans | 0 | 0 |
| `affine` · scan-specific scale and shift | 0 | +0.2573 |
| `mix` · affine plus a gated low-rank update | 0 | +0.2573 |

Only the two scan-dependent modes respond. They agree because the mixing gate stays at zero in this test. A [separate test](tests/test_model.py#L136) opens the gate and checks the result against a dense matrix calculation. [Derivation](docs/method.md#checking-the-context-path)

These checks isolate the effect of scan context on logits. The [evaluation plan](docs/method.md#proposed-evaluation-on-held-out-scans) describes how to measure segmentation accuracy on held-out CT and MRI scans.

## The contrast reversal in a public MRI atlas

![Registered T1 and T2 templates with common gray and white matter masks at z = +24 mm.](figures/atlas.png)

The McGill ICBM 152 atlas offers a way to study contrast while holding anatomy fixed. I used the atlas tissue probability maps to select the same voxels on T1 and T2 at a threshold of 0.80. Median white matter intensity exceeds the gray matter median on T1 and falls below it on T2.

| Region | MRI | Gray matter | White matter |
|---|---|---:|---:|
| Slice | T1w | 6,640 | **8,715** |
| Slice | T2w | **5,422** | 4,039 |
| Volume | T1w | 6,681 | **8,775** |
| Volume | T2w | **5,385** | 3,957 |

Intensities are in arbitrary units. Compare tissues within each row. The masks in this figure come from the atlas itself.

[Source and attribution](docs/atlas.md) · [Measurements](results/atlas-contrast.csv) · [Plot code](plot.py)

To reproduce the measurements, install the plotting dependencies and explicitly download five public TemplateFlow files (about 45 MB). Once cached, `python plot.py --check` runs offline.

```bash
python -m pip install -r requirements-plot.txt
python plot.py --download --check
```

Run `python plot.py` with the cached files to redraw the figure. For a synthetic contrast reversal with the noise, blur and brightness field fixed, run `python -m scanseg.profile`. [Single-factor control](docs/method.md#isolating-a-contrast-reversal)
