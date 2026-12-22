# Step 2 · SGFormer v2

Run [Step 1](../step1_preprocessing/) first. The [configuration](config.yaml) defines the split and model settings. Run commands from the project root.

```bash
python step2_SGFormer/step2_main.py
```

SGFormer trains on the [SGA-PL pseudo-label for ARCADE image 02](../datasets/ARCADE/SGA_PL/2_fake_label.png) by default. If SGA-PL is unavailable, use `--high-dice` or set `data.training_target` to `step1_2` to train on the [automatic High Dice mask](../datasets/README.md#sga-pl-and-the-step-12-alternative). The two modes save checkpoints separately. Manual vessel masks are reserved for evaluation.

The model uses structural features at scales 1, 2, and 3 and response maps from Step 1. Separate MLPs encode the eigenvalue and orientation inputs. Each branch applies four Transformer layers to a 5×5 window. Gated cross-attention lets the eigenvalue branch query orientation features. The prediction head combines the central 3×3 tokens from both branches.

## Training and inference

For faster hyperparameter tuning, `patch.sample_step: 4` reduces the number of training patches per epoch. The grid shifts each epoch while validation pixels stay fixed.

The masked log-BCE loss weights positive targets by 0.135 and applies a logarithmic penalty to the portion of the negative loss above 1. AdamW uses a constant learning rate of 0.005 for 200 epochs.

| Use | `inference.step` | `inference.views` | Effect |
| --- | ---: | ---: | --- |
| Fast tuning (default) | 3 | 1 | Non-overlapping 3×3 outputs and a single view reduce inference time. |
| Final inference | 1 | 8 | Average overlapping predictions across eight rotations and reflections. |

This command runs final inference with the latest `last.pt` without retraining or editing the YAML.

```bash
python step2_SGFormer/step2_main.py --skip-train --set inference.step=1 --set inference.views=8
```

## Custom inference

After training on ARCADE, run these commands for each new set of images. You can delete the ARCADE preprocessing cache and keep the training directory.

```bash
python run_pipeline.py --dataset mydata --step 1
python run_pipeline.py --dataset mydata --step 2 --skip-train
python run_pipeline.py --dataset mydata --step 3
```

For a first run without weights, use `python run_pipeline.py --dataset mydata` to prepare both datasets. Add `--high-dice` to Step 2 when reusing weights trained on High Dice masks.

## Step 2 script options

| Option | Effect |
| --- | --- |
| `--skip-train` | Load weights from the latest completed training run. |
| `--dataset mydata` | Predict masks for custom images prepared by Step 1 without requiring labels. Training still uses the configured ARCADE cases. |
| `--cases 01,03` | Process only the listed case IDs. Use filenames without extensions. |
| `--visualize 0` | Skip preview generation. |
| `--no-save-prob` | Skip saving probability maps. Step 3 will not be able to use this run. |

Checkpoints are stored under `datasets_pipeline_outputs/ARCADE/step2_training/`. If that run group has no completed run, Step 2 also checks `step2_SGFormer/runs/` for existing checkpoints. Load only trusted weights. See the [output guide](../datasets_pipeline_outputs/).

Run `python -m unittest discover -s tests` from this directory. The tests need no preprocessing.
