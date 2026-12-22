# SGFormer

SGFormer segments blood vessels with a dual-branch Transformer trained on pseudo-labels from **SGA-PL**, our manual-free labeling method.

## Quick start

Run from the project root in a Python 3.10 environment. The ARCADE example needs about 2.4 GB of disk space and supports CPU or CUDA.

```bash
python -m pip install -r requirements.txt
python run_pipeline.py
```

SGFormer trains on image **02** and evaluates the other 28. Find masks and `metrics.csv` in the newest run under `datasets_pipeline_outputs/ARCADE/step3_output_Postprocess/`.

| Task | Command |
| --- | --- |
| [Preprocess](step1_preprocessing/) | `python run_pipeline.py --step 1` |
| [Train and predict](step2_SGFormer/) | `python run_pipeline.py --step 2` |
| [Postprocess and evaluate](step3_postprocessing/) | `python run_pipeline.py --step 3` |
| Repeat final inference with eight views | `python run_pipeline.py --step 2 --skip-train --final` |

After repeating Step 2, rerun Step 3 to refresh the final masks.

## Segment your own images

Place unlabeled PNGs in [datasets/mydata/](datasets/mydata/). This command trains on ARCADE and predicts on your images. Add `--skip-train` to reuse a trained model.

```bash
python run_pipeline.py --dataset mydata
```

## Without SGA-PL

Use [Step 1.2 High Dice masks](datasets/README.md#sga-pl-and-the-step-12-alternative) for training and postprocessing. Manual vessel annotations are only needed to compute evaluation metrics.

```bash
python run_pipeline.py --high-dice
```

## Architecture

[![SGA_PL pseudo-label generation](docs/figures/SGA_PL.png)](docs/figures/SGA_PL.pdf)

[![SGFormer with gated cross-attention](docs/figures/SGFormer.png)](docs/figures/SGFormer.pdf)

## Data availability

[ARCADE-29-refined](https://doi.org/10.5281/zenodo.25430808) is shared under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Other datasets are omitted due to licensing restrictions. See [data sources and evaluation limits](datasets/README.md).

[Output guide](datasets_pipeline_outputs/) · [MIT license](LICENSE) · Run tests with `python -m unittest`.
