# Herlev evaluation files and reproduction instructions

## Check the results without a GPU

Run these commands from the repository root with Python 3.11. The checker needs NumPy. Figure generation also needs Matplotlib.

```bash
python -m pip install numpy matplotlib
python -B code/check_results.py
python -B code/plot_S1_fig.py --output S1_fig.pdf
```

The checker aligns predictions by image ID, checks labels and probabilities, and recalculates accuracy, macro-F1, confusion matrices and paired statistics where available. It checks overlap and timing summaries against individual records. For Tables 10 and 11, the archive contains classification summaries and per-image segmentation overlap scores. The checker verifies the classification summaries and checks per-image classifications if supplied. For Table 12, it also checks the individual CCCID predictions. The S1 figure script draws the three recorded confusion matrices.

## Where to find each result

Paths below are relative to [results/evaluation](results/evaluation/) unless specified.

| Experiment | Files | Interpretation |
| --- | --- | --- |
| Herlev split, Table 4 | [splits](results/evaluation/splits/) | 733 images in the CV pool, 184 in the fixed test set. Each pool image is held out in the validation fold listed in folds.csv (0–4). The segmentation split uses 549 training and 184 validation images from the pool. |
| Tables 6–8 and S1 Fig | [revision_expert_s42](results/evaluation/revision_expert_s42/) | Per-image five-fold ensemble probabilities and statistical comparisons. The original SWA procedure includes additional training. |
| Matched SWA | [revision_swa_matched_s42](results/evaluation/revision_swa_matched_s42/) | Final weights and averaged weights from the same 15-epoch trajectory. |
| Table 9 | [revision_remaining](results/evaluation/revision_remaining/) | Region-mean ablation at seed 42 and repeated training at seeds 42, 43 and 44. The split and folds remain fixed. Seed 42 draws on the two directories above. |
| Tables 10 and 11 | [pgu_original](results/evaluation/pgu_original/) and [original summaries](results/) | Per-image segmentation overlap. Table 10 uses pgu_ensemble.json and pgu_gray_swa.json. Table 11 uses deploy_gap.json. Expert references use expert_ensemble.json and expert_gray_swa.json. |
| Table 12 | [cccid](results/evaluation/cccid/) | Frozen Herlev ensembles on 888 central planes from [CCCID v2](https://doi.org/10.5281/zenodo.20807462). The [prediction file](results/evaluation/cccid/cccid_external_predictions.csv) contains 2,664 rows, one per cell and method. The summary records the label mapping, class counts and confusion matrices. |
| Table 13 | [timing](results/evaluation/timing/) | Per-image latencies and benchmark settings, including peak memory, for nine scenarios. |
| Additional PGU selection check | [validation_check](results/evaluation/validation_check/) | Separate experiment with a validation-selected segmentation checkpoint. |

Each Herlev prediction row identifies an image, true class, method, predicted class and three probabilities in Normal, LSIL, HSIL+ order. The original PGU training script selects its checkpoint by test-set nucleus Dice. The validation check selects by validation nucleus Dice at 256 pixels. The two mask sources yield different classifier results. Keep their files separate.

## Reproduce the experiments

Follow the [main README](README.md) for the Herlev layout, dependencies, trained classifier paths and cache generation. The benchmark used Python 3.11.13, PyTorch 2.6.0+cu118, torchvision 0.21.0+cu118 and an NVIDIA A40. The archived splits have relative image paths. For a fresh split, use sorted filenames within each class in `code/cervical_cell_classify/dataset_herlev.py` and check the ordered image IDs against the supplied manifest.

The commands below use Bash. Enter `code/` once. For a fresh training run, use a clean checkout with the dataset in place.

```bash
cd code
python run_herlev_experiment.py --track all --device cuda --seed 42
```

For the archived evaluations, use the original fold checkpoints and masks in the README locations. Weights, images and caches are external inputs. Retraining can change the predictions. The two export scripts check archived counts and stop on mismatches. Newly generated files stay under the working directory, separate from the archived results.

```bash
python export_herlev_revision_predictions.py --device cuda
python run_herlev_matched_swa.py --device cuda
EXPERT=../results/evaluation/revision_expert_s42/expert_seed42_predictions.csv
MATCHED=../results/evaluation/revision_swa_matched_s42/matched_swa_predictions.csv
python run_herlev_remaining_revision.py --task ablation --device cuda --expert-predictions "$EXPERT"
python run_herlev_remaining_revision.py --task multiseed --device cuda --expert-predictions "$EXPERT" --matched-predictions "$MATCHED"
```

The last two commands reuse the archived seed-42 reference predictions. To use regenerated references, point the variables at the corresponding new files. The following commands use the original PGU masks and weights. Cache comparison also requires the prepared PGU data and its index.

```bash
PGU=pgu_net/weights/train_PG_256/best_model.pth
python check_herlev_old_pgu.py --old-cache ../seg_cache/pgu --weights "$PGU"
python run_herlev_remaining_revision.py --task pgu-overlap --expert-cache ../seg_cache/expert --pgu-cache ../seg_cache/pgu --out-dir revision_remaining/original --device cpu
python pgu_net/run_herlev_cccid_external.py --mode prepare
python pgu_net/run_herlev_cccid_external.py --mode evaluate --pgu-weights "$PGU"
python pgu_net/herlev_revision_benchmark.py --cpu-threads 1 --warmup 20 --pgu-weights "$PGU"
```

The CCCID preparation step downloads and verifies the three class archives. CCCID results go to `revision_remaining/cccid_external/`. Runtime and peak memory depend on the hardware and software environment.

With the original classifier checkpoints and PGU masks, you can optionally run `python export_pgu_predictions.py --device cuda` from `code/` to generate per-image classification CSVs for Tables 10 and 11 in `revision_remaining/original_tables/`.

### Separate validation-selected PGU run

Start from prepared PGU data. Use a fresh destination for the alternative masks and weights. The commands below perform additional training.

```bash
VAL=pgu_net/weights/train_PG_256_revision_s42
MASKS=pgu_net/outputs/revision_val_masks
mkdir -p "$MASKS" ../seg_cache/pgu_val
python pgu_net/train_PG_revision.py --weights-dir "$VAL" --seed 42 --device cuda
python pgu_net/predict.py --weights "$VAL/best_model.pth" --split all --for-cls --device cuda --output-dir "$MASKS"
python -m cervical_cell_classify.precompute_pgu_segmentation --pred-root "$MASKS" --pdata-index pgu_net/data/Pdata/pdata_index.json --cache-root ../seg_cache/pgu_val
python run_herlev_remaining_revision.py --task pgu --pgu-cache ../seg_cache/pgu_val --out-dir revision_remaining/validation_check --expert-predictions ../results/evaluation/revision_expert_s42/expert_seed42_predictions.csv --device cuda
```
