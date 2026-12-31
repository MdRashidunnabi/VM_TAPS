# VM-TAPS

VM-TAPS matches video tracklets of the same person across aerial and ground cameras. A tracklet is a sequence of frames from one camera. Given a query tracklet, the model embeds its frames and ranks gallery tracklets by distance. The IJCB paper studies how viewpoint, apparent scale and motion affect retrieval at drone altitudes of 80 m and 120 m.

[IEEE paper](https://doi.org/10.1109/IJCB65343.2025.11410658) · [Publication record](https://dblp.org/rec/conf/icb/RashidunnabiHNLP25) · [Source code](https://github.com/MdRashidunnabi/VM_TAPS) · [AG-VPReID challenge and data access](https://agvpreid25.github.io/)

| Model and experiment files | Purpose |
| --- | --- |
| [Model](model/make_model_clipreid.py) | Model factory, camera-specific adapters, temporal attention, memory modules and retrieval features |
| [Configuration](configs/vit_clipreid.yml) | ViT-B/16, eight frames per tracklet, image size, batch sizes and optimization settings |
| [Dataset reader](datasets/set/agreidvid.py) | Reads train, query and gallery tracklets for the selected direction |
| [Training](train_main.py) · [Evaluation](eval_main.py) | Command-line entry points for the examples below |

## Install

On Linux with a compatible NVIDIA driver, run the following from a terminal. The Python 3.12 environment was exercised on an RTX 5080 with PyTorch 2.9.0 and CUDA 12.8.

```bash
git clone https://github.com/MdRashidunnabi/VM_TAPS.git
cd VM_TAPS
conda create -n vm-taps python=3.12 pip -y
conda activate vm-taps
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests -v
```

Training requires CUDA. The second value printed by the check should be `True`. The first run downloads the OpenAI CLIP ViT-B/16 backbone to `~/.cache/clip/` and checks its SHA-256 digest. Set `CLIP_CACHE_DIR` to choose another cache directory. This download supplies the initialization weights. VM-TAPS training produces the retrieval checkpoint.

<details>
<summary>Original PyTorch environment</summary>

For hardware and drivers compatible with CUDA 11.3, the original project specified Python 3.8, PyTorch 1.11.0 and torchvision 0.12.0. Use a separate environment. The CPU builds of these versions were also checked for checkpoint evaluation.

```bash
conda create -n vm-taps-legacy python=3.8 pip -y
conda activate vm-taps-legacy
python -m pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
python -m pip install -r requirements.txt
```

</details>

## Prepare AG-VPReID

Obtain the competition data from the [organizers](https://github.com/agvpreid25/AG-VPReID) or the [Kaggle data page](https://www.kaggle.com/competitions/agvpreid25/data). Set `DATA_ROOT` to the directory containing these splits. Run the remaining commands from the repository root in the same shell.

```bash
export DATA_ROOT="/absolute/path/to/AG-VPReID"
export RUN_DIR="logs/vm-taps"
```

```text
AG-VPReID/
├── train/
├── case1_aerial_to_ground/
│   ├── query/
│   └── gallery/
└── case2_ground_to_aerial/
    ├── query/
    └── gallery/
```

Each split contains `<numeric-person-id>/<tracklet-name>/*.jpg`. Keep the original frame names and their `C<number>` camera identifiers. Frames are sorted by filename. The reader assigns consecutive class labels to training identities and preserves the original identity numbers across query and gallery. Evaluation also reads the training directory to reconstruct the model dimensions. Use the same training split and model configuration that produced the checkpoint.

## Train

Use a **labeled validation split** for the selected direction. Validation computes Rank-1 and mean average precision (mAP), so it needs matching identities in different cameras. Keep held-out test identities separate from model selection. Official blind test data can be used to export rankings after training.

```bash
python train_main.py --data-root "$DATA_ROOT" --output_dir "$RUN_DIR" --eval_case case1
```

The training entry point first extracts CLIP features for the training identities and then runs the optimizer configured under `SOLVER.STAGE2`. The supplied configuration uses seed `1234`, 100 epochs and validation every two epochs. The checkpoint with the largest sum of Rank-1 and mAP is written to `$RUN_DIR/best_model.pth.tar`. The latest validation checkpoint is `$RUN_DIR/checkpoint_ep.pth.tar`. Use a separate output directory for each experiment. Additional configuration overrides are trailing key–value pairs, for example `SOLVER.SEED 1234 DATALOADER.NUM_WORKERS 4`.

## Evaluate

These commands load the best checkpoint from the run directory and write results for each direction separately. To use a checkpoint stored elsewhere, add `--checkpoint /path/to/checkpoint.pth.tar`.

```bash
python eval_main.py --data-root "$DATA_ROOT" --output_dir "$RUN_DIR" --eval_case case1
python eval_main.py --data-root "$DATA_ROOT" --output_dir "$RUN_DIR" --eval_case case2
```

| Output under the run directory | Contents |
| --- | --- |
| `results/case1/all/result.txt` | Labeled aerial-to-ground mAP and CMC ranks supported by the gallery size |
| `results/case1/all_mat/tracklet_rankings.csv` | One row per query with up to ten gallery tracklet names, nearest first |
| `results/case1/all_mat/evaluation_results.mat` | Query–gallery distance matrix, identities, camera IDs and tracklet names |

Case 2 writes the same files under `results/case2/`. For a **blind challenge split**, use `--rankings-only` for each direction and follow the organizer’s sample submission format. Use a separate output directory for the blind results.

```bash
python eval_main.py --data-root "$DATA_ROOT" --output_dir "$RUN_DIR" --eval_case case1 --rankings-only --custom_output_dir blind/case1
python eval_main.py --data-root "$DATA_ROOT" --output_dir "$RUN_DIR" --eval_case case2 --rankings-only --custom_output_dir blind/case2
```

For altitude-specific evaluation, prepare a split from the appropriate benchmark metadata. For example, `--altitude 80` reads query and gallery from `$DATA_ROOT/all_day_all_ids_80_meters/<case-directory>/` and uses the original `$DATA_ROOT/train/`. The flag selects an existing split. Altitude cannot be inferred from the directory names in the combined competition layout.

## Paper results and reproducibility

| Drone altitude | Overall Rank-1 | Overall mAP |
| --- | ---: | ---: |
| 80 m | 73.68% | 75.73% |
| 120 m | 69.45% | 71.63% |

These are the overall values reported in the [IJCB paper](https://doi.org/10.1109/IJCB65343.2025.11410658). The release was smoke-tested with synthetic tracklets through training, checkpoint loading, labeled evaluation in both directions and blind ranking export. The paper-trained checkpoint and exact altitude-split manifests are unavailable in this repository. Independent verification of the table requires those artifacts.

Two implementation details matter when comparing to the paper. The default `make_model` selects `build_transformer`, whose temporal module is called without view IDs, so its optional view-conditioned memory branch is bypassed. The inherited adapter routing uses camera IDs below 3, 3–5, and 6 or higher as its three groups. The [benchmark documentation](https://github.com/agvpreid25/AG-VPReID#data-structure) identifies C0/C1 as CCTV, C2/C3 as wearable and C4/C5 as UAV. The original model routing is preserved for checkpoint compatibility. Record the revision, camera mapping, split, configuration overrides and checkpoint used for each comparison.

## Cite VM-TAPS

Md Rashidunnabi, Kailash A. Hambarde, João C. Neves, Vasco Lopes, and Hugo Proença. “VM-TAPS: View-specific Memory with Temporal and Scale Awareness Framework for Video-based Cross-View Person Re-Identification.” *2025 IEEE International Joint Conference on Biometrics (IJCB)*, pp. 1–9, 2025. [DOI](https://doi.org/10.1109/IJCB65343.2025.11410658) · [GitHub citation metadata](CITATION.cff)

```bibtex
@inproceedings{rashidunnabi2025vmtaps,
  author    = {Md Rashidunnabi and Kailash A. Hambarde and João C. Neves and Vasco Lopes and Hugo Proença},
  title     = {{VM-TAPS}: View-specific Memory with Temporal and Scale Awareness Framework for Video-based Cross-View Person Re-Identification},
  booktitle = {2025 IEEE International Joint Conference on Biometrics (IJCB)},
  year      = {2025},
  pages     = {1--9},
  doi       = {10.1109/IJCB65343.2025.11410658}
}
```

## About the first author

Md Rashidunnabi studies video-based person re-identification across viewpoints and sensing modalities. Two related publications illustrate this work.

- M. Rashidunnabi, K. Hambarde, and H. Proença. “Causality and ‘In-the-Wild’ Video-Based Person Re-Identification: A Survey.” *Electronics* 14(13), 2669, 2025. [Paper](https://doi.org/10.3390/electronics14132669)
- M. Rashidunnabi, K. A. Hambarde, J. C. Neves, V. Lopes, and H. Proença. “Regime-Aware RGB-D Video Person Re-Identification from Top Views.” *IJCB*, pp. 1–10, 2026. [Paper](https://doi.org/10.1109/IJCB69177.2026.11800831) · [Project](https://github.com/MdRashidunnabi/MAT-ReID)

## Acknowledgments

VM-TAPS builds on the [AG-VPReID TF-CLIP baseline](https://github.com/agvpreid25/AG-VPReID/tree/main/baselines/tfclip) and [OpenAI CLIP](https://github.com/openai/CLIP). The positional-embedding resize follows the [Vision Transformer implementation](https://github.com/google-research/vision_transformer/blob/00883dd691c63a6830751563748663526e811cee/vit_jax/checkpoint.py#L224). The visual-prompt initialization draws on the [PyTorch truncated-normal implementation discussion](https://discuss.pytorch.org/t/implementing-truncated-normal-initializer/4778/12).
