# Tissue contrast on a common MRI grid

[Atlas comparison](../figures/atlas.png) · [Numerical results](../results/atlas-contrast.csv) · [Sampling code](../scanseg/atlas.py) · [Plot code](../plot.py)

The [McGill ICBM 152 nonlinear atlas](https://nist.mni.mcgill.ca/icbm-152-nonlinear-atlases-2009/) provides population averages of acquired MRI scans after registration. I used the asymmetric 2009c release, as distributed by [TemplateFlow](https://github.com/templateflow/tpl-MNI152NLin2009cAsym). This comparison uses the T1-weighted and T2-weighted templates, a brain mask, and gray and white matter probability maps.

## Reproduce the comparison

```bash
python -m pip install -r requirements-plot.txt
python plot.py --download --pdf outputs/atlas.pdf
```

The download is opt-in. The script caches five compressed NIfTI files in the ignored `data/` directory. It checks SHA-256 digests on every run and refuses changed files. To use an existing copy offline, pass the directory containing the five files to `python plot.py --data data` (substitute the cache directory for `data`). With the files cached, `python plot.py --check` recalculates every quartile and compares all 24 values with the stored CSV to its displayed precision. This command leaves the results untouched. The default tests work without a download.

All filenames begin with `tpl-MNI152NLin2009cAsym_res-01_` and end in `.nii.gz`. The [source manifest](../scanseg/atlas.py) fixes the five suffixes and digests. The [TemplateFlow metadata](https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/template_description.json) identifies the release and spatial resolution.

## Which locations enter the calculation?

1. Verify all five arrays have shape 193 × 229 × 193 and the same 1 mm grid. The first voxel center is at (−96, −132, −78) mm. The axes point toward right, anterior and superior. Read the intensities with the NIfTI slope and intercept applied.
2. Intersect the brain mask with each tissue probability map at a threshold of 0.80. Require two nonempty, disjoint regions. Areas shown in dark gray belong to the brain mask but fall outside both samples.
3. For the axial plane at MNI z = +24 mm (zero-based index 102), use the identical voxel sets in the T1w and T2w templates. Repeat with all eligible voxels in the volume. The full volume includes this plane.
4. Calculate the 25th, 50th and 75th percentiles in the original template units, using linear interpolation. Save the values to [CSV](../results/atlas-contrast.csv) to three decimal places. The chart expresses the same quartiles in thousands of arbitrary units.

The displayed plane has anatomical left on the left and anterior at the top. I cropped all three panels to the same brain extent with a 5 mm margin. The scale bar spans 20 voxels. Each grayscale panel uses its own 0.5th and 99.5th percentiles inside the slice’s brain mask as display limits. These limits never enter the measurement. There is no image synthesis or model inference in this figure.

## What does the comparison establish?

Both spatial summaries show higher median intensity in white matter on T1w and higher median intensity in gray matter on T2w. Compare tissue ordering within each sequence. Signal amplitudes depend on the acquisition and processing pipeline. The interquartile ranges describe variation across selected template voxels. They do not quantify uncertainty across subjects.

The probability maps are atlas products, so they cannot serve here as independent labels for evaluating segmentation. This example provides no estimate of accuracy on individual scans, performance across sites, or transfer between CT and MRI. The [synthetic training examples](method.md) use separate generated tensors.

## Attribution and reuse

**ICBM 152 Nonlinear Asymmetrical template version 2009c** · [McGill source and terms](https://nist.mni.mcgill.ca/icbm-152-nonlinear-atlases-2009/) · [TemplateFlow license](https://github.com/templateflow/tpl-MNI152NLin2009cAsym/blob/master/LICENSE) · [Fonov et al., 2009](https://doi.org/10.1016/S1053-8119%2809%2970884-5) · [Fonov et al., 2011](https://doi.org/10.1016/j.neuroimage.2010.07.033)

Copyright (C) 1993–2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University.

The atlas terms permit reuse, modification and distribution with the copyright notice retained. They apply to the underlying atlas and its derivatives. The atlas figure and the summary table are derived from this atlas. The figure includes the notice for standalone use.

[Back to the project](../README.md)
