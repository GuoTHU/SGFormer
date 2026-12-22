# Step 3 · Segmentation postprocessing

Run these commands from the project root. Step 3 reads probability maps from the latest complete Step 2 run for the selected dataset. It writes a binary PNG mask with values 0 and 255 for each image, keeping the original filename.

```bash
python step3_postprocessing/step3_main.py --evaluate
python step3_postprocessing/step3_main.py --dataset mydata
```

ARCADE uses `core` by default. It combines each image’s structural responses and model predictions with its own pseudo-label. Step 3 follows the source recorded by Step 2, either SGA-PL or the Step 1.2 High Dice binary mask. Use `--high-dice` to select Step 1.2 explicitly.

Custom images use `ridges` by default, which requires no pseudo-labels. The default input selection checks that the latest custom predictions match the current images and RoI masks.

| Method | Inputs and processing |
| --- | --- |
| `core` | Probability map, pseudo-label, and structural responses with vessel core protection |
| `adaptive` | Region-specific fusion of the probability map, pseudo-label, and structural responses |
| `full` | Probability map, structural responses, and pseudo-label diffusion |
| `light` | Probability map and pseudo-label |
| `ridges` | Probability map and structural responses |

Use `--method` to choose a method. For methods that require pseudo-labels on custom data, use `--high-dice` or place binary masks in `datasets/mydata/SGA_PL/`. For example, the mask for `patient_A.png` should be named `patient_A_fake_label.png`.

- `--case 01 10` selects specific cases.
- `--prob-dir` specifies a directory containing 2D floating-point `.npy` probability maps.
- `--out-dir` specifies a new output directory that does not yet exist.
- `--evaluate` scores ARCADE predictions. It reads reference annotations and RoI masks only after generating all predictions.

## Configuration

[config.yaml](config.yaml) contains the dataset defaults, adaptive fusion and cleanup settings, core protection weights, ridge detectors, and SGA_PL fusion profiles. The batch entry point and both single-image scripts in [methods/](methods/) use this file. Use `--config path/to/config.yaml` to load a separate copy. The batch option `--method` overrides the default. With `--prob-dir`, choose matching images and responses yourself.

If a mask is empty, inspect the raw Step 2 prediction and image resolution. Several filters use pixel areas, so aggressively downsampled images may lose small vessels.

Run `python -m unittest discover -s tests` from the `step3_postprocessing/` directory to execute the postprocessing tests.
