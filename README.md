# EigDiff: Eigen Selection for Preference-Based Diffusion Fine-Tuning

PCA-based data selection for fine-tuning text-to-image diffusion models
(Stable Diffusion 1.5 and PixArt-alpha) under Direct Preference Optimization
(DPO).

## Layout
```
SD/       Stable Diffusion 1.5 pipeline
PixArt/   PixArt-alpha pipeline (train_scripts/ holds the trainer + selection)
dataset_creation/  All scripts to get and adapt the data sets to the Diffusion-DPO format with the embedding script, used in this paper. 
```

## Environment
```
  We used Python 3.12.3
  python -m venv eigdiff
  source eigdiff/bin/activate
  pip install -r requirements.txt
```

## Dataset Names and How to Get Them
Run the dataset steps from the repo root; they write their outputs there.
- **pick** — Pick-a-Pic v1 (pickapic-anonymous/pickapic_v1). The trainers take `--dataset_name pickapic-anonymous/pickapic_v1`, the other scripts `pick`.
- **hpdv2** — Run `unpack_hpdv2.py` to unzip tars (https://huggingface.co/datasets/ymhao/HPDv2/tree/main) + jsons from the link. `create_hpdv2.py` to get the set at `hpdv2_pickapic_format/`. Put `train.tar.gz`, `test.tar.gz` and `test.json` in `data/`, and `train.json` in `data/train/`.
- **rapidata** — `split_rapidata.py` (writes `train_rapidata.txt` /
  `test_rapidata.txt`) then `create_dataset_rapidata.py` to get the set at
  `processed_rapidata_dataset_bytes/`.


## End-to-end Pipeline

1. **Create datasets** - previous step
2. **Build embeddings** (from the repo root; the same file serves both backbones):
   ```
   python dataset_creation/get_embeddings.py --dataset_name <dataset_name>  --seed 42 \
       --data_dir . --out_dir all_embeddings
   ```
   Pick-a-pic can be used with `cache_dir` instead; pass the same one to every script that loads it.
   Pick, HPDv2, Rapidata Save `X` (chosen) and `Y` (rejected).

   Coreset baselines are selected beforehand, once per dataset and seed, on the chosen images
   (32×32 pixels for `kcenter`, `facility_location`, `kmeans++`; CLIP ViT-B/16 for `semdedup`):
   ```
   python dataset_creation/get_baseline_features.py --dataset_name <dataset_name> --seed 42 --features pixels
   python dataset_creation/get_baseline_features.py --dataset_name <dataset_name> --seed 42 --features clip
   python dataset_creation/select_baselines.py --dataset_name <dataset_name> --seed 42 --strategy kcenter
   ```
   Pass `--budget` as in training: the trainer rejects a selection whose n or k differs.
3. **Train** — edit and run the batch script, or call the trainer directly with the script's `accelerate launch`
   line and flags:
   ```
   ln -s ../all_embeddings ../baseline_indices .     # From SD path and from PixArt path
   chmod +x train_command.sh / chmod +x train_SD_batch.sh
   ./train_SD_batch.sh                 # From SD path
   ./train_command.sh              # From PixArt path
   ```
   The trainers read `all_embeddings/`, `baseline_indices/` and the local datasets relative to the folder they run in,
   hence the links; for the local datasets, set `TRAIN_DATA_DIR=".."` in the batch script.
   Selection hyperparameters: `--budget` (k, the number of selected samples), `--threshold` (τ).
   Ablation flags: `--random`
   (random-selection baseline, count-matched to the EigDiff subset), `--full`
   (full-scale baseline, no selection).
   Coreset baselines: `--strategy` (`eigdiff` by default, or `kcenter`, `facility_location`,
   `kmeans++`, `semdedup`, with the same budget k).

   The batch scripts hold the Rapidata settings. The paper's runs used, per dataset (`--max_train_steps` =
   epochs × selected rows / batch, rounded down; 3 epochs on SD1.5 and 1 on PixArt-alpha):

   | dataset | `--budget` | `--threshold` | SD1.5 steps / warmup | PixArt-alpha steps / warmup |
   |---|---|---|---|---|
   | pick | 7168 | 0.2 (SD1.5), 0.4 (PixArt-alpha) | 3584 / 75 | 1792 / 35 |
   | hpdv2 | 14336 | 0.6 (SD1.5), 0.4 (PixArt-alpha) | 7168 / 150 | 3584 / 75 |
   | rapidata | 7168 | 0.2 | 3584 / 150 | 1792 / 35 |

   > The selection indices are into the tie-filtered, seed-shuffled (and, for
   > pick/hpdv2, 100k-capped) working set. The embeddings in step 2 must be built
   > with the **same `--seed`** as training, or the indices will not align (the
   > trainer raises an error if they don't).
4. **Inference** over a directory of trained runs
   (`<exp_dir>/<run>/checkpoint-N/lora/pytorch_lora_weights.safetensors`) For SD1.5
   (the PEFT adapter in `<exp_dir>/<run>/checkpoint-N/`) For PixArt
   ```
   python SD/inference.py       --dataset <dataset_name> --exp_dir RUNS [--checkpoint N]
   python PixArt/inference_pixart.py --dataset <dataset_name> --exp_dir RUNS [--checkpoint N]
   ```
   Writes one image per validation prompt + a `metadata.csv` per run, into `inference_<exp_dir>/` (SD1.5) or
   `generated_<exp_dir>/` (PixArt).
6. **Score** the generated images, from the folder step 4 ran in, passing the bare folder name it wrote:
   ```
   python SD/pickscore.py   --paths <inference_dir>      # natural image datasets
   python SD/scores_unique.py --paths <inference_dir>
   ```
   `scores_unique.py` prints the scores for each run.
