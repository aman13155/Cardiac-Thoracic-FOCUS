# FOCUS Fetal Cardiac and Thoracic Segmentation

Comparative deep-learning experiments for fetal cardiac and thoracic segmentation and
cardiothoracic ratio (CTR) estimation using the FOCUS dataset.

> **Important:** This project is described in the supplied notebook as fetal heart/thorax
> segmentation. It should not be presented as a chest-radiograph project unless the dataset
> and imaging modality are independently confirmed to be chest radiographs.

## Models

The training configuration evaluates five architectures:

1. U-Net (`unet`, base width 32)
2. Attention U-Net (`attn_unet`, base width 32)
3. Wide U-Net (`unet_w`, base width 64)
4. Wide Attention U-Net (`attn_unet_w`, base width 64)
5. FCN with a ResNet-50 backbone (`fcn`), initialized without pretrained weights

**Terminology note:** The `_w` variants in the code are wider models (base channels 64).
They do not use a separate class-weighted loss. In the manuscript, call them *Wide U-Net*
and *Wide Attention U-Net*, unless another weighting mechanism exists in a different version
of the project.

## Dataset organization

The notebook expects a dataset directory with this structure:

```text
FOCUS-dataset/
├── training/
│   ├── images/
│   └── annfiles_mask/
├── validation/
│   ├── images/
│   └── annfiles_mask/
└── testing/
    ├── images/
    ├── annfiles_mask/
    └── annfiles_ellipse/
```

The notebook output records 200 training, 50 validation, and 50 testing samples.
Do not upload the dataset or patient/subject images unless the dataset licence and
applicable consent/ethics permissions explicitly allow redistribution.

## Training configuration

- Input size: 512 × 352 (width × height)
- Input: grayscale image; output: two independent sigmoid masks (cardiac and thorax)
- Epochs: 60
- Batch size: 8
- Optimizer: AdamW
- Initial learning rate: 0.001
- Weight decay: 0.0001
- Scheduler: cosine annealing
- Loss: 0.5 × soft Dice loss + 0.5 × binary cross-entropy
- Random seeds: 0, 1, 2
- Best checkpoint selected using mean validation Dice across the two structures
- Test predictions and ground truth masks saved under `/kaggle/working/preds`

## Running on Kaggle

1. Create a Kaggle Notebook and attach the permitted FOCUS dataset.
2. Select a GPU accelerator.
3. Run `src/train.py` from a notebook cell:

```python
!python /kaggle/working/src/train.py
```

4. Run the analysis after training:

```python
!python /kaggle/working/analysis/analyze.py
```

If the files are stored elsewhere, pass the prediction directory, dataset root, and output
directory as three command-line arguments:

```bash
python analysis/analyze.py PREDS_DIR DATASET_ROOT OUT_DIR
```

## Analysis outputs

The analysis script computes:

- Per-image Dice and IoU, summarized over three seeds
- Bootstrap confidence intervals over test images
- Selected paired Wilcoxon signed-rank comparisons
- Mask-area CTR and ellipse-derived CTR metrics
- Bland–Altman and scatter plots

The paired-comparison p-values are **not corrected for multiple comparisons** in this
version. The reported CTR no-skill baseline is based on the mask-derived ground-truth CTR.
Do not claim that a model outperforms the baseline: the supplied results show that every
model's mask-based CTR MAE is above 0.0259.

## Repository layout

```text
.
├── notebooks/
│   └── focus_segmentation_kaggle.ipynb
├── src/
│   └── train.py
├── analysis/
│   └── analyze.py
├── results/
├── figures/
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproducibility and reporting notes

- The notebook contains an earlier three-model experiment as well as the later five-model
  experiment. `src/train.py` is extracted from the later five-model cell.
- The original notebook is retained in `notebooks/` for provenance.
- Record the exact Kaggle dataset version, notebook version, library versions, GPU type,
  and date of each experiment before publication.
- Use the exact imaging modality and anatomical terminology supported by the dataset.
- Check dataset redistribution rights and any required ethics/consent statements.

## Citation

Add the official FOCUS dataset citation and any relevant method citations here after verifying
the dataset documentation and publication details.

## License

A licence has not been selected. Choose one only after checking ownership and redistribution
permissions for the code and dataset.
