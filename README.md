<img src="assets/paper-title.png" width="1394" alt="A Scaling Study for fMRI Foundation Models"><br><img src="assets/title-divider.svg" width="1394" height="12" alt="">

<p align="center"><a href="https://arxiv.org/abs/2609.27232"><img src="assets/link-paper-05.svg" width="81" height="39" alt="Paper"></a>&nbsp;<a href="https://www.fmriatlas.com/models/scaling-study"><img src="assets/link-paper-website-05.svg" width="134" height="39" alt="Paper website"></a>&nbsp;<a href="https://huggingface.co/derrz2/NeuroJEPA"><img src="assets/link-weights-05.svg" width="119" height="39" alt="Weights"></a>&nbsp;<a href="https://derrz2.github.io/"><img src="assets/link-personal-website-05.svg" width="178" height="39" alt="Personal website"></a>&nbsp;<a href="https://fmriatlas.com/"><img src="assets/link-team-05.svg" width="207" height="39" alt="More from our team"></a></p>

<a href="assets/scaling-overview.gif"><picture><source media="(prefers-reduced-motion: reduce)" srcset="assets/scaling-overview.png"><img src="assets/scaling-overview.gif" width="1394" alt="Animated overview of compute scaling, NeuroJEPA, joint data-model scaling, and diminishing returns from repeated exposure"></picture></a>

NeuroJEPA: pretrained fMRI encoders, feature extraction, and downstream evaluation.

<a id="install"></a>

### <img src="assets/section-1.svg" width="540" height="36" alt="Install">

Platform: **Linux** &ensp; Python: **3.10** &ensp; Working directory: **Repository root**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -c requirements/constraints-py310.txt -e ".[train,test]"
```

[CPU-only, Conda, and dependency lock](docs/ENVIRONMENT.md).

<a id="load-checkpoints"></a>

### <img src="assets/section-2.svg" width="540" height="36" alt="Load checkpoints">

The two checkpoints used for the final baseline comparisons in our paper are provided in this GitHub repository under `checkpoints/`. More checkpoints are available on [Hugging Face](https://huggingface.co/derrz2/NeuroJEPA).

| Variant | Parameters | Feature dimension |
| --- | ---: | ---: |
| `2m` | 2.65M | 128 |
| `10m` | 10.42M | 256 |

```python
import torch
from neurojepa import load_model

encoder = load_model("2m", device="cpu")  # or "10m", device="cuda"
x = torch.randn(2, 100, 200)              # synthetic (samples, ROI, time)
with torch.inference_mode():
    features = encoder(x)               # (2, 128); 10m: (2, 256)
```

<a id="extract-features"></a>

### <img src="assets/section-3.svg" width="540" height="36" alt="Extract features">

Prepare the following files in `data/`:

| Input | Format |
| :--- | :--- |
| `X_{train,val,test}.npy` | Preprocessed float arrays `(N, 100, 200)` |
| `y_{train,val,test}.npy` | Aligned integer labels `(N,)` |

Keep subjects disjoint across splits. This API does not crop or normalize inputs.

```bash
# Change 2m to 10m for the larger encoder; use --device cpu without a GPU.
for split in train val test; do
  python examples/extract_features.py --variant 2m \
    --input data/X_${split}.npy --output outputs/2m/${split}_features.npy \
    --batch-size 16 --device cuda
done
```

<a id="downstream-train--val-selection--test"></a>

### <img src="assets/section-4.svg" width="540" height="36" alt="Downstream evaluation">

Reuse the original `finetune.py` pipeline:

| Train | Validation | Test |
| :--- | :--- | :--- |
| Fit the probe | Select C | Evaluate the selected model |

No refitting on train+val.

```bash
python examples/linear_probe.py \
  --train-features outputs/2m/train_features.npy --train-labels data/y_train.npy \
  --val-features outputs/2m/val_features.npy --val-labels data/y_val.npy \
  --test-features outputs/2m/test_features.npy --test-labels data/y_test.npy \
  --output-dir outputs/2m/probe
```

Default C grid: `1e-5 … 1e3`; selection loss: `1 - val accuracy`.
Results: `metrics.json`, `test_predictions.npy`, `test_probabilities.npy`, `probe.npz`.
Use new output paths when rerunning.

<a id="manifest-based-training--fine-tuning"></a>

### <img src="assets/section-5.svg" width="540" height="36" alt="Training &amp; fine-tuning">

Prepare `data/{train,val,test}.csv` with `Path,subject,label` columns.
Each Path points to a `(ROI, time)` NumPy sample. See [data format](docs/DOWNSTREAM.md).

```bash
python scripts/make_downstream_config.py --variant 2m --mode linear_probe --output outputs/configs/probe.yaml
python finetune.py --config outputs/configs/probe.yaml --output_dir outputs/downstream
```

Use `--mode full_finetune` to train encoder + head, or `--mode frozen_head`
to train only the head. Adjust task settings in the generated YAML.

<a id="tests"></a>

### <img src="assets/section-6.svg" width="540" height="36" alt="Tests">

```bash
python -m pip check
python scripts/verify_environment.py --device cpu
python scripts/verify_environment.py --device cuda --pretrain-smoke
python -m pytest -q tests
```

<a id="pretraining"></a>

### <img src="assets/section-7.svg" width="540" height="36" alt="Pretraining">

Set your data paths in `configs/pretrain_example.yaml`, then run:

```bash
python pretrain.py --config configs/pretrain_example.yaml --output_dir outputs/pretrain
```

---

[Third-party notices](THIRD_PARTY_NOTICES.md) · Project-wide license pending.

<a id="repository-layout"></a>

### <img src="assets/section-8.svg" width="540" height="36" alt="Repository Layout">

```text
fMRI-Scaling/
├── checkpoints/       # Pretrained 2.65M and 10.42M encoder weights
├── neurojepa/         # Public API for loading pretrained encoders
│   └── configs/       # Encoder specifications and checkpoint metadata
├── examples/          # Feature extraction and train/val/test linear probing
├── configs/           # Pretraining and downstream configuration templates
│   └── backbone/      # Vision Transformer backbone settings
├── src/               # Core training and evaluation implementation
│   ├── data/          # Datasets, data loaders, and fMRI augmentations
│   ├── models/        # NeuroJEPA model and training objectives
│   │   ├── backbone/  # Vision Transformer encoders
│   │   ├── layer/     # Attention, normalization, and positional embeddings
│   │   └── lejepa/    # Bundled statistical tests used by SIGReg
│   ├── distributed/   # DDP and FSDP training helpers
│   └── utils/         # Checkpointing, optimization, and logging
├── scripts/           # Configuration generation and environment verification
├── tests/             # Tests for loading, configuration, and user workflows
├── requirements/      # Dependency constraints and Linux environment lock
├── docs/              # Environment setup and downstream data-format guides
├── assets/            # README figures, animation, logos, and headings
├── LICENSES/          # Retained third-party license text
├── pretrain.py        # Pretraining entry point
└── finetune.py        # Downstream probing and fine-tuning entry point
```

<a id="citation"></a>

### <img src="assets/section-9.svg" width="540" height="36" alt="Citation">

If you use this code or the pretrained models in your research, please cite:

```bibtex
@misc{ye2026scaling,
  title         = {A Scaling Study for {fMRI} Foundation Models},
  author        = {Wenhao Ye and Xuanye Pan and Junfeng Xia and
                   Junxiang Zhang and Junjie Yu and Mo Wang and Quanying Liu},
  year          = {2026},
  eprint        = {2609.27232},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2609.27232},
  url           = {https://arxiv.org/abs/2609.27232}
}
```
