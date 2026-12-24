# What should change when the contrast changes?

A light region in one image can be dark in the next. To test sensitivity to that reversal, keep the spatial labels fixed, render the same object twice and supervise both predictions with the same target. At prediction time the model needs just one volume.

The [public ICBM comparison](atlas.md) measures how gray and white matter contrast changes across registered MRI templates. The following modeling examples use separate synthetic inputs. No atlas voxels enter the loss, forward passes or gradient tests. The geometry, class count, channel widths and rendering controls are illustrative. This reference implementation contains no fitted model or clinical validation.

## 1. Two appearances on a single grid

[Geometry](../scanseg/phantom.py) · [Renderer](../scanseg/synthesis.py) · [Tests](../tests/test_synthesis.py)

The phantom uses nested curves and a taper along the depth axis. Its integer map $Y$ assigns a class to every site. For each appearance, draw an intensity $a_c$ per class, a vector of log-brightness slopes $b$, a blur axis and strength, and a noise level $\sigma$. For centered voxel coordinates $u$ in the normalized cube $[-1,1]^3$, the renderer computes

$$
I(u) = \operatorname{clip}_{[0,1]}
\left(K * [a_{Y(u)}\exp(b^\top u)] + \sigma\,\xi(u)\right),
\qquad \xi(u) \sim \mathcal{N}(0,1).
$$

The symmetric kernel $K=[s/4,1-s/2,s/4]$ averages along one axis with replicated edges. Its weights sum to one. A constant region stays constant under blur, while a boundary can lose contrast. Neither filtering nor the annotation mask changes the class map. A site excluded from scoring still contributes to image formation.

Each view has a local random generator. Reusing a seed with the same grid, class count and software environment reproduces its appearance independently of the other view. The optional geometric fixture uses fixed recipes with opposing contrast. The example below uses random draws instead.

```python
import torch
from scanseg.phantom import phantom
from scanseg.synthesis import render_view, synthesize_pair

labels = phantom(size=48, depth=7)
pair = synthesize_pair(labels, classes=8, seeds=(5, 19))
assert pair.images.shape == (2, 7, 48, 48)
assert torch.equal(pair.target.argmax(1).reshape_as(labels), labels)
assert torch.equal(render_view(labels, pair.appearances[1]), pair.images[1])
```

### Isolating a contrast reversal

The [profile calculation](../scanseg/profile.py#L45) uses a single 13 × 544 × 544 label volume. On slice 6, row 272, the label changes from class 5 to class 3 between columns 358 and 359. The two windows cover columns 335–354 and 363–382 inclusive, leaving four columns on either side of the boundary. Their locations come from the labels and stay fixed across renderings.

The original [A and B recipes](../scanseg/phantom.py#L12) change several factors together. For A′, [exchange the class intensities](../scanseg/profile.py#L12) assigned to 5 and 3 in A, from 0.75 and 0.34 to 0.34 and 0.75. Reuse the other class levels, brightness field, blur kernel and noise draw. Both intensities enter the renderer before the brightness gradient, blur, noise and clipping. Consequently, swapping them need not negate the measured difference exactly.

The [window checks](../tests/test_profile.py#L42) give a left-minus-right mean of +0.427 in A, −0.444 in A′ and −0.329 in B. These are input measurements at a single boundary. A and B illustrate a broader change in appearance. Neither view represents a specific imaging modality.

## 2. One scan supplies context for all its patches

[Network](../scanseg/model.py) · [Channel algebra](../scanseg/paired.py) · [Algebra checks](../tests/test_paired.py)

`ScanUNet.encode_scan` takes a single-channel tensor of shape `[B,1,D,H,W]`. It stacks the intensity map and three absolute forward differences, one per axis. At the upper edge, each difference is zero. Average pooling, a 3D convolution, GELU and global averaging yield an eight-dimensional code per volume. Five linear heads map the code to coefficients, one set per block.

`forward_patch` accepts a patch per batch row and the saved coefficients in the same row order. Call it repeatedly with the same coefficients for patches from that scan. Compute new coefficients after changing the scan or updating the network. A cache saves work and keeps the conditioning signal independent of patch placement. Local predictions can still change near patch boundaries.

| Block | Input channels | Output channels | Grid relative to input | Feature passed onward |
|---|---:|---:|---|---|
| E1 | 1 | 8 | Full | Pool to E2 and skip to D1 |
| E2 | 8 | 16 | Half | Pool to bridge and skip to D2 |
| Bridge | 16 | 32 | Quarter | Upsample to E2 grid |
| D2 | 32 + 16 | 16 | Half | Upsample to E1 grid |
| D1 | 16 + 8 | 8 | Full | Classifier |
| Classifier | 8 | $C$ | Full | Unnormalized class scores |

Every block applies two padded $3\times3\times3$ convolutions, each followed by GELU. Encoder skips branch **before** normalization. The main path then applies BatchNorm and channel modulation. Max pooling rounds down. Trilinear interpolation targets each skip's exact size, including odd dimensions. Each spatial dimension must have at least four sites.

### Separate the normalization reference from adaptation

BatchNorm uses stored means and variances in both training and evaluation modes. Its learned scale and offset remain trainable. This untrained example starts with the PyTorch defaults of zero mean and unit variance. The code demonstrates how statistics are held fixed. It does not estimate population moments.

**ScanMod** is the scan-conditioned channel modulation step after BatchNorm. Each block’s linear head predicts $\theta_\ell = (d,b,q)$ once from the full-volume code. In `mix` mode, ScanMod uses these coefficients to transform the normalized feature vector $h$ at each voxel.

$$
h' = M_\ell(h;\theta_\ell) = (1+\tanh d)\odot h + b + U\left[\tanh(q)\odot (Vh)\right].
$$

The basis matrices $V$ and $U$ project from the block width to rank two and back. Their weights are shared across scans. The gate selects the strength and sign of each component. The head starts at zero, so $h'=h$ for every mode at initialization. The basis matrices start nonzero so gradients can reach the gate.

| Mode | What can change after initialization? |
|---|---|
| `none` | No extra modulation. The underlying BatchNorm affine parameters remain trainable. |
| `common` | Head biases learn a scale and shift shared by all scans. |
| `affine` | Each scan supplies its own scale and shift. |
| `mix` | Each scan also controls the low-rank update. |

The common scale and shift can be absorbed into the trainable BatchNorm affine parameters. Comparing `common` with `none` therefore tests a change in parameterization. Switching to `affine` also activates the context encoder. Comparing `mix` with `affine` most directly tests the extra channel interaction. All modes fix the running statistics. To study the effect of freezing statistics itself, a separate comparison must vary the normalization reference during training while holding the evaluation reference fixed.

### Checking the context path

The [context test](../tests/test_model.py#L34) renders two synthetic cubes of side eight. Their left halves both have intensity 0.5. The right half changes from 0.2 to 0.8. Only the left half enters the patch network. Each call to [`encode_scan`](../scanseg/model.py#L109) sees the complete volumes.

All four modes use the same network weights. With the heads at zero, each mode reproduces the unmodulated logits on both patches. To test the full path with a known signal, one context filter reads intensity at the kernel center. Pooling cells align with the boundary. The filter passes each half's intensity through GELU before global averaging. A single head weight routes this mean to a shift in the final block, and the classifier reads that channel with unit weight.

The test sets a bias of 0.25 on that shift and leaves the mixing gate at zero. Let $r$ be the right half's intensity and $c(r) = [\mathrm{GELU}(0.5) + \mathrm{GELU}(r)] / 2$. Relative to the unmodulated network, the shift in class 0 is zero in `none`, 0.25 in `common` and $0.25 + c(r)$ in both `affine` and `mix`. All other class scores stay fixed.

Comparing the brighter surroundings with the darker ones cancels the bias and the left half's contribution. The change is zero in `none` and `common`. In `affine` and `mix`, every patch voxel has the same change in the first class logit.

$$
\Delta z_0 = \frac{\mathrm{GELU}(0.8) - \mathrm{GELU}(0.2)}{2} \approx 0.2573.
$$

The change is a pre-softmax score difference under fixed test weights. It verifies that scan context can reach the classifier. Measuring an effect on accuracy or the value of mixing channels would require training and held-out labels. A [separate test](../tests/test_model.py#L136) activates the gate and checks the update against a dense matrix calculation. The [coefficient reuse test](../tests/test_model.py#L99) checks that two patches can share the same coefficients without rerunning the context encoder.

## 3. A supervised objective for the pair

[Objective wrapper](../scanseg/objective.py) · [Loss](../scanseg/paired.py) · [Optional network checks](../tests/test_model.py)

`paired_objective(model, pair)` stacks two views as batch rows for a shared network. Each row gets separate context. The wrapper takes the softmax over classes and flattens the spatial axes. For one pair with $N=DHW$ sites the shapes are

| Quantity | Shape |
|---|---|
| Rendered images | `[2,D,H,W]` |
| Model input | `[2,1,D,H,W]` |
| Logits | `[2,C,D,H,W]` |
| Probabilities for the loss | `[2,1,C,N]` |
| Shared one-hot target | `[1,C,N]` |
| Shared annotation mask | `[1,N]` |

The general loss accepts multiple examples per view. For each view, example and class, sum over the same annotated set $M$.

$$
\ell(p,y;M) = 1 -
\frac{2\sum_{i\in M}p_i y_i + \epsilon}
{\sum_{i\in M}p_i^2+\sum_{i\in M}y_i^2 + \epsilon}.
$$

The objective averages these losses equally across views, examples and classes. It adds no penalty for disagreement between the two predictions. An absent class with zero predicted mass contributes zero loss. An entirely unannotated example raises an error. Masking comes before multiplication so invalid values outside the annotated region stay out of the score.

## 4. What the checks establish

The [rendering tests](../tests/test_phantom.py) check geometry and reproducible output. The algebra tests check masking, symmetry, coefficient sharing and agreement with a dense channel transform. Run these CPU checks from the repository root without constructing a model.

```bash
python -m unittest discover -s tests -p 'test_[ps]*.py' -v
```

The [model tests](../tests/test_model.py) cover odd shapes, identity initialization, fixed statistics, trainable affine parameters and reuse of cached coefficients. The [initialization test](../tests/test_initialization.py) takes one Adam step on a pair of synthetic volumes. It checks that gradients reach the context encoder and both low-rank bases after the first update.

The [example](../example.py) uses a 32 × 32 × 8 phantom, appearance seeds 5 and 19, model seed 7 and a learning rate of 0.001. At each step it computes the coefficients for both views. It applies each set to the same two patches from view A, then reports the maximum absolute logit change over patches, classes and voxels. Both input views can differ throughout this test. The fixed-patch experiment above changes only the surrounding intensities. Neither test measures segmentation accuracy.

### Proposed evaluation on held-out scans

To separate the contributions of synthesis and conditioning, compare two training inputs (a repeated appearance or two independent appearances per label map) at each of two modes (`common` and `affine`). Draw the first appearance from the same distribution in both arms and keep the number of model evaluations per step equal. This comparison isolates the value of a second independent appearance per map. It does not compare synthetic training with training on real scans.

Match starting weights, label maps, optimization budget, preprocessing and held-out subjects across arms. Keep all scans from one subject in a single partition. Within CT and MRI, report paired differences between models on the same scans by structure. Include small structures separately because whole-object overlap can conceal local errors. No trained comparison is included here.

## Redrawing the architecture

The first page of [architecture.tex](../figures/architecture.tex) shows the scan encoder and patch network. The second expands one block in `mix` mode. In both diagrams, $T_\ell$ applies BatchNorm followed by ScanMod ($M_\ell$). The head $H_\ell$ supplies the raw coefficients $\theta_\ell = (d,b,q)$ for that block.

The README includes the finished diagrams. To edit them, use pdfLaTeX with TikZ, AMS math and symbols, Latin Modern and Helvetica (PSNFSS). Run these commands from the repository root.

```bash
python -m pip install "pymupdf>=1.24.3"
python figures/render.py
```

The [renderer](../figures/render.py) compiles the source with shell escape disabled and converts the math and labels to SVG paths. This keeps the lettering in place when a reader has different fonts installed. Add `--pdf outputs/architecture.pdf` to keep both pages in a single PDF.

For a print copy of the atlas comparison, run `python plot.py --pdf outputs/atlas.pdf` with the plotting dependencies and [verified atlas files](atlas.md).
