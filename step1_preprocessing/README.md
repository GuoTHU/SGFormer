# Step 1 · Image preprocessing and feature extraction

Run these commands from the project root. Omit `--dataset` to process all datasets with available inputs in [config.yaml](config.yaml).

```bash
python step1_preprocessing/step1_main.py --dataset ARCADE
python step1_preprocessing/step1_main.py --dataset mydata
```

ARCADE pairs images in `Image_raw/` with masks in `RoI/`. For custom data, put all PNG images directly in `datasets/mydata/` or in its `Image_raw/` subdirectory. The optional `RoI/` directory belongs at the dataset root in either layout. If you provide it, include one matching mask per image with the same filename and dimensions.

PNG extensions are case-insensitive. Use unique filenames, including across case variants. Step 2 and Step 3 restrict custom predictions to the supplied RoI. Rerun Step 1 after replacing an image or mask, even if you keep its filename.

Paths in the YAML file are relative to that file. Set `type` to `coronary`, `fundus`, or `auto` for per-image detection. Step 1 skips empty datasets marked `optional: true`. A directory containing only `.gitkeep` counts as empty.

## Run individual stages

Step 1 runs all stages in order by default. Use `--step` to run a single stage when the preceding outputs are available.

| Option | Script | Action |
| --- | --- | --- |
| `--step 1` | [step1_1_preprocess.py](step1_1_preprocess.py) | Preprocess images and save the floating-point cache and image manifest. |
| `--step 2` | [step1_2_high_dice.py](step1_2_high_dice.py) | Generate Jerman responses and High Dice masks. |
| `--step 3` | [step1_3_high_recall.py](step1_3_high_recall.py) | Generate High Recall heatmaps and refresh the offline comparison gallery. |
| `--step 4` | [step1_4_visualize.py](step1_4_visualize.py) | Refresh the offline gallery only. |
| `--step 5` | [step1_5_hessian_features.py](step1_5_hessian_features.py) | Compute Hessian features at integer scales 1 through 9 by default. |

Keep `hessian_features.max_sigma` at least as large as the largest scale in [Step 2](../step2_SGFormer/config.yaml). See the [output directory guide](../datasets_pipeline_outputs/README.md) for file locations.
