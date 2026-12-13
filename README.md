# LRET: Learnable Resizing for Large-Scale Histopathology Classification

TensorFlow/Keras code for classifying **large, high-resolution histology patches** (512–2048 px) into **74 tissue and tumor classes**, together with end-to-end **whole-slide image (WSI)** inference.

Standard CNNs and ViTs expect inputs of about 224–256 px. Shrinking a 1024 px histology field to that size with plain bilinear resizing throws away fine cellular detail. This repository puts a **trainable front end** in front of the backbone instead, so the network learns how to reduce the image as part of training. The repository compares three set-ups:

| Tag in file names | Front end | Defined in |
|---|---|---|
| `ORG` | None: the baseline backbone on a plainly resized input | `models/PathNet_TF_V1.py` (`get_actual_*`, `*_BL`) |
| `LR` / `GLR` | **Learnable resizer**: convolution and residual blocks around a bilinear resize, added back to the plain resize | `models/LR_models.py`, `models/LR_ViT*.py` |
| `Path` / `HFE` | **Learned convolutional stem** that downsamples the large input into feature maps before the backbone | `models/PathNet_TF_V1.py` (`get_Path_*`, `get_HDFE`) |

These front ends are paired with many ImageNet-style backbones: ResNet50 / ResNet50V2, DenseNet121, EfficientNetB6 / B7 / V2M, InceptionV3, Xception, VGG19, ConvNeXt (Base / Large / XLarge), NASNet, ResNetRS152 and Vision Transformers.

---

## Repository layout

```
.
├── train_Path_ResNet50_74CLS_project_histology_MGPUs_demo.py        # training (multi-GPU)
├── train_Path_ResNet50_CM_74CLS_project_histology_MGPUs_HPC_demo.py
├── train_Path_DenseNet121_74CLS_project_histology_MGPUs_demo.py
├── train_Path_ENetV2_74CLS_project_histology_MGPUs_demo.py
├── test_DCNN_LR_Large_scale_74CLS_histology_analysis_demo.py         # patch-level testing
├── test_KDB_histology_analysis_512X_independent_test_sets_*.py      # independent test sets (512 px)
├── test_WSI_end_to_end_BT74cls_*.py                                 # WSI-level inference
├── test_WSI_end_to_end_..._post_processing_*_top_15_final.py        # merge slide predictions with clinical labels
├── models/
│   ├── LR_models.py             # learnable resizer + CNN backbones
│   ├── LR_models_bicubic.py     # same, with bicubic interpolation
│   ├── LR_ViT*.py, ViT_*.py     # ViT classifiers, with and without the resizer (256–1024 px)
│   ├── PathNet_TF_V1.py         # "Path" models: learned stem + backbone, and baselines
│   ├── PathNet*.py, LR_CL_models.py
│   └── patch_to_subpatch_*.py   # split large patches into sub-patches
├── train_utils/train_helper.py  # file counting, class weights for imbalanced classes
├── db_utils/                    # dataset preparation, shuffle/split, stain normalization, sampling
├── wsi_utils/                   # WSI reading, patch-level inference, merging, heat maps
│   └── NAS/                     # separate project: liver steatosis / inflammation / fibrosis segmentation (R2U-Net)
└── utils/                       # general helpers, Grad-CAM, CAMELYON / PCam data preparation, logs
```

---

## Requirements

The main code was developed with **Python 3.8** and **TensorFlow 2.x**. It uses `tf.keras.utils.image_dataset_from_directory`, `tf.distribute.MirroredStrategy` and Keras preprocessing layers.

```bash
pip install "tensorflow>=2.9" tensorflow-datasets numpy pandas scipy scikit-learn scikit-image \
            opencv-python pillow matplotlib seaborn openslide-python
```

OpenSlide needs its system library as well (`apt install openslide-tools` or `conda install -c conda-forge openslide`). The `wsi_utils/NAS/` subproject has its own pinned `requirements.txt` for TensorFlow 2.4.1.

---

## Data

**Data, trained models and labels are not included.**

Training expects class-per-folder image directories, which `image_dataset_from_directory` reads:

```
<dataset_path_train>/
├── <class_01>/  *.png / *.jpg
├── <class_02>/
└── ... (74 classes)
```

Validation and test sets follow the same layout. Class weights are computed automatically from the number of images in each folder to handle class imbalance (`train_helper.get_class_weights`).

Most scripts have **hard-coded absolute paths** from the author's environment (for example `/scratch_space/malom/...` and `/research/rgs01/...`). Override them with the command-line arguments, or edit the defaults.

---

## Training

```bash
python train_Path_ResNet50_74CLS_project_histology_MGPUs_demo.py \
    --project_name 74CLS_Path_ResNet50 \
    --dataset_path_train /path/to/train/ \
    --input_height 1024 --input_width 1024 \
    --target_height 256 --target_width 256 \
    --num_class 74 --batch_size 32 --num_epochs 50 --num_gpus 2
```

The DenseNet121 and EfficientNetV2-M variants work the same way. Each script uses all visible GPUs through `MirroredStrategy`, saves the best checkpoint by validation score, writes the final model, and plots the training curves.

To train the learnable-resizer models, swap the model builder for one in `models/LR_models.py` (for example `get_model_LR_with_ResNet50_without_TOP`) or in `models/LR_ViT*.py`.

Outputs are written to `experimental_logs/<project_name>/` (checkpoints, `trained_model/`, training plots).

---

## Testing

**Patch level:** accuracy and per-class results on a held-out test folder:

```bash
python test_DCNN_LR_Large_scale_74CLS_histology_analysis_demo.py \
    --project_name 74CLS_LR_ResNet50 --dataset_path_test /path/to/test/
```

**Independent test sets:** `test_KDB_histology_analysis_512X_*` evaluates 512 px patches from external databases (for example a Kather colorectal set, lung and adipose tissue) and can produce feature heat maps.

**Whole-slide images:** `test_WSI_end_to_end_BT74cls_*` runs the classifier over the patches of each slide and aggregates the patch predictions into slide-level outputs, with visual overlays. It supports `.svs` / `.tif` (TCGA) and `.ndpi` (EBRAINS) slides, as well as folders of pre-extracted 1024 px patches.

**Post-processing:** the `*_post_processing_*_top_15_final.py` scripts merge slide predictions (top-1 to top-15) with TCGA glioma clinical and survival labels into CSV / NPY tables.

`wsi_utils/TCGA-06-0154-...with_pred_logs.jpg` is an example of a slide-level prediction overlay.

---

## Known issues

- **Missing modules.** Some WSI test scripts import `wsi_utils.wsi_utils_functions` and `wsi_utils.wsi_inference_GLR`, which are not in the repository. The `GLR` WSI scripts and parts of the other WSI scripts will not run until these are added. `wsi_utils/wsi_inference.py` is present.
- **Hard-coded paths and debug imports.** Many scripts have hard-coded paths and import `pdb`.
- **Committed build files.** `__pycache__/` and `*.pyc` files are committed and can be ignored.
- **Separate subproject.** `wsi_utils/NAS/` is an unrelated liver NASH segmentation project with its own models and requirements.
- **Sample images.** `db_utils/` contains a few sample images used to test preprocessing.

## Citation

If you use this code, please cite the associated publication : 

Alom, Md Zahangir, Quynh T. Tran, and Brent A. Orr. "Learned image resizing with efficient training (LRET) facilitates improved performance of large-scale digital histopathology image classification models." Heliyon 12, no. 14 (2026). 

## License

No license has been specified yet. Contact the author before reusing or redistributing the code.

## Contact

Md Zahangir Alom ([@zahangir83](https://github.com/zahangir83))
