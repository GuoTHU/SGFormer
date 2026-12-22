# Pipeline outputs

The pipeline creates a separate directory for each dataset at `datasets_pipeline_outputs/<dataset>/`. It creates all required subdirectories automatically.

| Subdirectory | Contents |
| --- | --- |
| `step1_1_output_preprocess/` | Preprocessing cache and image manifest |
| `step1_2_output_HighDiceJerman/` | Jerman responses, binary masks, and previews |
| `step1_3_output_HighRecallHeatmap/` | High Recall heatmaps, binary masks, and previews |
| `step1_4_output_WebVisualization/` | Offline comparison gallery. Open `index.html` in a browser. |
| `step1_5_output_StructuralFeature/` | Multiscale Hessian features and original images |
| `step2_training/<group>/<timestamp>/` | Under ARCADE only. Model weights, training settings, curves and logs. High Dice runs use a separate group. |
| `step2_output_SGFormer/<timestamp>/` | Probability maps in `vis/test/prob/`, masks in `vis/test/binary/`, and optional previews. ARCADE metrics go in `test/`. |
| `step3_output_Postprocess/<method_timestamp>/` | Final masks and, when evaluation is enabled, `metrics.csv` |

Step 1 updates files with matching names on each run. Steps 2 and 3 create new directories for each run. Each training group and prediction directory uses `latest.txt` to identify the latest complete run. Partial predictions do not replace it. Step 3 records its source Step 2 run in `run.json`.

Keep `ARCADE/step2_training/` if you plan to reuse a model. Outputs may contain private images and filenames. Exclude them from shared archives.
