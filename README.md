![A Scaling Study for fMRI Foundation Models](assets/header.svg)

<p><a href="https://arxiv.org/abs/2609.27232"><img src="assets/link-paper.svg" width="86" height="34" alt="Paper ↗"></a> <a href="https://derrz2.github.io/"><img src="assets/link-personal-website.svg" width="178" height="34" alt="Personal website"></a> <a href="https://fmriatlas.com/"><img src="assets/link-team.svg" width="187" height="34" alt="More from our team ↗"></a> <a href="#install"><img src="assets/link-quick-start.svg" width="118" height="34" alt="Quick start ↓"></a></p>

NeuroJEPA: pretrained fMRI encoders, feature extraction, and downstream evaluation.

[![Figure 3: Training trajectories and data–model-size relationships during training.](assets/fig3.jpg)](assets/fig3.jpg)

<p align="center"><sub>Figure 3 · Training trajectories and data–model-size relationships. Click to view the full-resolution figure.</sub></p>

| Use the encoder | Evaluate downstream | Train & verify |
| :--- | :--- | :--- |
| [Install](#install) · [Load](#load-checkpoints) · [Extract](#extract-features) | [Linear probe](#downstream-train--val-selection--test) · [Fine-tune](#manifest-based-training--fine-tuning) | [Tests](#tests) · [Pretrain](#pretraining) |

<a id="install"></a>

### <img src="assets/section-1.svg" width="540" height="54" alt="1. Install">

| Platform | Python | Working directory |
| :--- | :--- | :--- |
| Linux | 3.10 | Repository root |

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -c requirements/constraints-py310.txt -e ".[train,test]"
```

[CPU-only, Conda, and dependency lock](docs/ENVIRONMENT.md).

<a id="load-checkpoints"></a>

### <img src="assets/section-2.svg" width="540" height="54" alt="2. Load checkpoints">

Both encoder checkpoints are included in `checkpoints/`.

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

### <img src="assets/section-3.svg" width="540" height="54" alt="3. Extract features">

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

### <img src="assets/section-4.svg" width="540" height="54" alt="4. Downstream evaluation">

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

### <img src="assets/section-5.svg" width="540" height="54" alt="5. Training &amp; fine-tuning">

Prepare `data/{train,val,test}.csv` with `Path,subject,label` columns.
Each Path points to a `(ROI, time)` NumPy sample. See [data format](docs/DOWNSTREAM.md).

```bash
python scripts/make_downstream_config.py --variant 2m --mode linear_probe --output outputs/configs/probe.yaml
python finetune.py --config outputs/configs/probe.yaml --output_dir outputs/downstream
```

Use `--mode full_finetune` to train encoder + head, or `--mode frozen_head`
to train only the head. Adjust task settings in the generated YAML.

<a id="tests"></a>

### <img src="assets/section-6.svg" width="540" height="54" alt="6. Tests">

```bash
python -m pip check
python scripts/verify_environment.py --device cpu
python scripts/verify_environment.py --device cuda --pretrain-smoke
python -m pytest -q tests
```

> 22 tests passed on Linux; CPU/CUDA loading and synthetic downstream workflows verified.
> These checks do not reproduce paper metrics. Windows/multi-GPU are not verified.

<a id="pretraining"></a>

### <img src="assets/section-7.svg" width="540" height="54" alt="7. Pretraining">

Set your data paths in `configs/pretrain_example.yaml`, then run:

```bash
python pretrain.py --config configs/pretrain_example.yaml --output_dir outputs/pretrain
```

---

[Third-party notices](THIRD_PARTY_NOTICES.md) · Project-wide license and paper citation pending.
