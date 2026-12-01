# Experimental Results

Source: uploaded Kaggle notebook, final analysis cell. Test set: 50 images. Five architectures; three seeds per architecture. Values below are transcribed from the notebook's analysis output.

## Segmentation

Mean ± standard deviation across seeds. The 95% confidence intervals are bootstrap intervals over images using seed-averaged scores.

| Model | Cardiac Dice | 95% CI | Thorax Dice | 95% CI | Cardiac IoU | Thorax IoU |
|---|---:|---:|---:|---:|---:|---:|
| U-Net | 0.871 ± 0.011 | [0.843, 0.894] | 0.921 ± 0.007 | [0.905, 0.934] | 0.785 ± 0.017 | 0.858 ± 0.011 |
| Wide U-Net | 0.890 ± 0.005 | [0.874, 0.904] | 0.920 ± 0.002 | [0.903, 0.935] | 0.807 ± 0.007 | 0.858 ± 0.003 |
| Attention U-Net | 0.880 ± 0.008 | [0.850, 0.901] | 0.923 ± 0.006 | [0.906, 0.937] | 0.797 ± 0.008 | 0.861 ± 0.010 |
| Wide Attention U-Net | 0.874 ± 0.010 | [0.856, 0.890] | 0.912 ± 0.005 | [0.893, 0.929] | 0.782 ± 0.017 | 0.845 ± 0.009 |
| FCN | 0.910 ± 0.002 | [0.900, 0.919] | 0.942 ± 0.001 | [0.929, 0.952] | 0.837 ± 0.003 | 0.893 ± 0.002 |

## Paired comparisons

A minus B, per-image and seed-averaged. Wilcoxon signed-rank p-values are unadjusted for multiple comparisons. The source notebook reports p-values rounded to four decimal places; `0.0000` should be interpreted as p < 0.00005 at that display precision, not as a probability of exactly zero.

See `paired_comparisons.csv` for the selected comparisons reported by the notebook. The original analysis output contains a repeated Wide Attention U-Net versus Wide U-Net comparison; it is listed once in this CSV.

## CTR reference values

- Mask-derived ground-truth CTR: mean 0.234, SD 0.034, minimum 0.155, maximum 0.330.
- Ellipse-annotation-derived CTR: mean 0.233, SD 0.034.
- Correlation between mask-derived and ellipse-derived reference CTR: r = 0.999.
- No-skill baseline MAE: 0.0259 (predicting the mean CTR of the other images for each image).

## CTR from predicted-mask areas

| Model | MAE | RMSE | Pearson r | Bias | Limits of agreement |
|---|---:|---:|---:|---:|---:|
| U-Net | 0.043 ± 0.005 | 0.058 ± 0.007 | 0.475 ± 0.023 | -0.018 ± 0.007 | [-0.126, +0.091] |
| Wide U-Net | 0.038 ± 0.002 | 0.054 ± 0.001 | 0.474 ± 0.029 | -0.009 ± 0.008 | [-0.112, +0.095] |
| Attention U-Net | 0.039 ± 0.002 | 0.055 ± 0.003 | 0.461 ± 0.028 | -0.012 ± 0.006 | [-0.118, +0.094] |
| Wide Attention U-Net | 0.044 ± 0.003 | 0.061 ± 0.005 | 0.429 ± 0.039 | -0.016 ± 0.004 | [-0.132, +0.099] |
| FCN | 0.028 ± 0.001 | 0.039 ± 0.002 | 0.533 ± 0.054 | -0.001 ± 0.007 | [-0.076, +0.075] |

## CTR from ellipses fitted to predicted masks

| Model | MAE | RMSE | Pearson r | Bias | Limits of agreement |
|---|---:|---:|---:|---:|---:|
| U-Net | 0.042 ± 0.007 | 0.056 ± 0.009 | 0.521 ± 0.077 | -0.015 ± 0.008 | [-0.122, +0.091] |
| Wide U-Net | 0.037 ± 0.002 | 0.051 ± 0.003 | 0.516 ± 0.086 | -0.006 ± 0.007 | [-0.106, +0.093] |
| Attention U-Net | 0.037 ± 0.002 | 0.051 ± 0.003 | 0.554 ± 0.043 | -0.008 ± 0.006 | [-0.108, +0.091] |
| Wide Attention U-Net | 0.043 ± 0.006 | 0.061 ± 0.006 | 0.472 ± 0.106 | -0.013 ± 0.005 | [-0.130, +0.104] |
| FCN | 0.029 ± 0.002 | 0.041 ± 0.004 | 0.512 ± 0.106 | -0.000 ± 0.009 | [-0.080, +0.079] |

## Interpretation cautions

1. FCN has the strongest reported segmentation metrics in this experiment.
2. Every mask-based CTR MAE (including FCN at 0.028) is higher than the no-skill baseline MAE of 0.0259. Do not claim CTR predictive improvement over that baseline.
3. The paired p-values are uncorrected for multiple testing.
4. The 50-image test set is small; external validation is needed.
5. These are fetal cardiac/thoracic FOCUS dataset results as described in the notebook. Preserve that modality and terminology in the paper unless the dataset documentation establishes otherwise.
