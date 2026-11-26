# Conditional face generation on FairFace

**Academic project developed in collaboration with my classmate Maryem.** Can a generator produce realistic faces *and* follow a requested combination of attributes? We compare a conditional GAN baseline with a pure-PyTorch implementation of conditional StyleGAN2-ADA. Both generate **128 × 128** images conditioned on five age bands, two gender labels and seven demographic group labels from FairFace.

![Synthetic age variations generated from the same latent seed](results/figures/controle_age.png)

*Same latent seed, different requested age band. The model generates each face; it does not edit an input photograph. Holding the seed fixed does not guarantee identity preservation.*

## Results

| Recorded metric | cGAN · step 38,000 | StyleGAN2-ADA · step 78,125 |
|---|---:|---:|
| Training images seen (thousands) | 2,432 | 2,500 |
| FID, 50k generated (lower is better) | 37.38 | **9.07** |
| Age-band agreement | 38.5% | **45.4%** |
| Gender-label agreement | 89.1% | **91.5%** |
| Demographic-group agreement | 46.4% | **59.2%** |
| All three labels correct together | 17.1% | **25.0%** |
| Inception Score | 3.16 | 3.56 |
| Within-condition LPIPS diversity | 0.461 | 0.464 |

**Image quality improved more than joint control.** FID compares 50,000 generated images with 64,599 real **training** images. Conditions follow the real label distribution and truncation is disabled (ψ = 1). Attribute agreement answers a different question: an independent classifier scores 100 samples per condition, weighting all 70 combinations equally. On a balanced sample of real validation photos, that classifier matches all three labels only **33.0%** of the time. Agreement measures consistency with this judge, not a person's identity or a guarantee of fairness.

The later cGAN checkpoint (step 41,144) scored **37.72**, not 37.38. The table uses step 38,000 consistently across metrics. Real-image references for IS and LPIPS are 3.98 and 0.484; neither metric alone rules out memorization or mode collapse.

Recorded evidence: [FID50k](results/eval_final_fid50k.json) · [attribute control at ψ = 1](results/eval_control_psi1.json) · [control at ψ = 0.7](results/eval_control_psi07.json) · [IS and LPIPS](results/eval_quality.json). The curve below is a **separate 10k-sample sweep**, not the 50k benchmark.

![FID during training against thousands of images seen](results/evaluation/fid_curve.png)

## How it works

| Stage | Implementation and engineering decisions |
|---|---|
| [Data preparation](src/prepare.py) | Validate JPEGs and annotations, filter to ages 20–69 and build memory-mapped NumPy arrays. The recorded corpus contains 64,599 training and 8,100 validation images. [PyTorch datasets](src/dataset.py) separate sampling, augmentation and normalization for generation and classification. |
| [Conditional GAN](src/models/cgan) | Concatenate attribute embeddings with latent noise; upsample with nearest-neighbor interpolation and convolution. The recorded baseline uses sum pooling and R1 regularization in the discriminator. |
| [StyleGAN2-ADA](src/models/stylegan) | A conditional mapping network produces styles for modulated convolutions. A projection discriminator and adaptive discriminator augmentation train without custom compiled CUDA operators. The [recorded run](results/stylegan/v1/config.json) disabled R1 and path-length regularization; evaluation uses exponential moving average generator weights. |
| [Evaluation](src/eval) | Both generators share a sampling interface. A three-head ResNet-18 judge trained on real photos measures attribute agreement; TorchMetrics supplies FID, IS and LPIPS. |
| [Interactive studio](src/studio.py) | The local [Gradio app](app.py) exposes seeded generation, attribute sweeps, interpolation and layer-wise style mixing. Manipulations use mapped styles and fixed synthesis noise. |

![Synthetic style-mixing grid](results/figures/melange_styles.png)

## Run locally

**To explore the results, no installation is necessary:** browse the [synthetic gallery](results/figures) and the linked JSON files. The public repository does **not** ship FairFace, trained weights or a hosted demo.

### 1. Install

Use a fresh Python environment (e.g. Python 3.12). Run commands from the repository root. Choose a matched `torch` / `torchvision` pair from the [official PyTorch installer](https://pytorch.org/get-started/locally/) for your OS and hardware. CPU is sufficient for the architecture checks; training is intended for a CUDA GPU.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# On Linux/macOS instead: source .venv/bin/activate
# Example for an NVIDIA system with a compatible driver and CUDA 12.8 wheels:
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

For CPU, replace the CUDA install line with the CPU command from the PyTorch installer. The classifier and evaluation backbones may download pretrained weights on first use. Dependency lower bounds are not a lockfile for the original experiment.

### 2. Try the architecture checks or the demo

```bash
python -m src.check_stylegan --device cpu --res 16 --batch-size 2
python -m src.check_cgan --device cpu --res 128 --batch-size 2
```

These checks exercise shapes, conditioning and gradient flow with synthetic inputs. The cGAN check skips its additional real-batch test if the cache is absent.

**Demo:** supply a trusted StyleGAN checkpoint produced by this project; no FairFace dataset or classifier checkpoint is needed for inference. Run `python app.py --checkpoint checkpoints/stylegan/v1/step_0078125.pt` and open the local Gradio URL. Use `--port 7861` if needed. `python -m src.check_studio` runs the studio checks using the default checkpoint path.

### 3. Rebuild the data and train (optional)

Obtain the **0.25 padding** archive and label CSVs from [FairFace](https://github.com/joojs/fairface). Place `train/` and `val/` inside `data/fairface-img-margin025-trainval/`, and `fairface_label_train.csv` and `fairface_label_val.csv` directly inside `data/`.

```bash
python -m src.prepare --res 128
python -m src.check_data --res 128
```

The following commands start full training runs, **not smoke tests**. Use distinct run names to avoid overwriting existing logs or checkpoints.

```bash
python -m src.training.train_cgan --name my_baseline --epochs 40 --batch-size 64
python -m src.training.train_stylegan --name my_stylegan --kimg 2500 --batch-size 32
python -m src.training.train_classifier --name my_judge --epochs 10
```

### 4. Evaluate a trained generator

With the prepared cache and trained weights in place, substitute your own checkpoint paths. The examples below use the historical StyleGAN and judge filenames. Both commands are substantially more expensive than the architecture checks.

```bash
python -m src.eval.evaluate --checkpoints checkpoints/stylegan/v1/step_0078125.pt --classifier checkpoints/classifier/attributes.pt --num-fid 50000 --accuracy-psi 1.0 --out results/local_fid_control.json
python -m src.eval.quality --checkpoints checkpoints/stylegan/v1/step_0078125.pt --out results/local_quality.json
```

Generators can be compared in one call by passing multiple paths to `--checkpoints`. Recomputing the historical table requires the exact checkpoints, including cGAN step 38,000. The [baseline configuration](results/baseline/baseline/config.json) records a resumed run. Seeds and saved parameters aid comparisons; they do not guarantee bitwise reproduction across hardware, batch sizes or resumed training.

## Data rights and limitations

FairFace: Kimmo Karkkainen and Jungseock Joo, *FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age for Bias Measurement and Mitigation*, WACV 2021 ([paper](https://openaccess.thecvf.com/content/WACV2021/html/Karkkainen_FairFace_Face_Attribute_Dataset_for_Balanced_Race_Gender_and_Age_WACV_2021_paper.html)). The [dataset maintainers](https://github.com/joojs/fairface) list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Obtain the data upstream; attribution does not waive privacy or likeness rights. No redistribution of dataset photos, author-trained checkpoints or third-party pretrained weights is offered here. The dataset license is not a license for this project's code or weights.

The controls reproduce FairFace's coarse annotations, not self-reported identities. Balanced sampling changes training exposure; it does not correct label bias. Age bands including children and teenagers were excluded, but a requested age is not an age guarantee. Outputs are synthetic, not verified anonymous. This is a generation experiment, not a system for classifying people or making decisions about them.
