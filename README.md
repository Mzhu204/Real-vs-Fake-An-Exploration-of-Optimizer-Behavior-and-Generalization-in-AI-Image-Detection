# An-Exploration-of-Optimizer-Behavior-and-Generalization-in-AI-Image-Detection
The rampant rise of generative models has degraded trust in all forms of digital media and has led to incredible amounts of fraud and misinformation. However, methods of detection of inauthentic media are still being developed. I used this project as a way to learn more about the AI image detection through an optimization lens.

## Key Findings
![Batch Size & Sharpness](results_plots_and_csvs/plots/5_roc_and_pr_curves.png)
1. **In-Distribution Parity, Divergent Dynamics (Part 1):** Across all five optimizers (**SGD, SGD + Momentum, SGD + NAG, RMSprop, and Adam**) on Midjourney vs. Real classification, final test performance is nearly identical (**AUROC: 0.888–0.905**, **AUPRC: 0.888–0.901**). However, training loss trajectories split sharply between SGD-family and adaptive optimizers—plain SGD with a large learning rate hits a loss plateau ("noise ball") and gets kicked out of flat basins.
![Batch Size & Sharpness](results_plots_and_csvs/plots/1_step_size_stability.png) 
3. **Sharp OOD Generalization Drop Across Generators (Part 2):** Models trained on Midjourney vs. Real achieve **83–85% accuracy** in-distribution, transfer moderately to diffusion peers like **SD1.5 (71–74%)** and **Wukong (64–67%)**, and collapse near random chance on structurally different generators like **BigGAN (~49–50%)** and **VQDM (~49–53%)**.
![Batch Size & Sharpness](results_plots_and_csvs/plots_generalization/gen_1_heatmap_acc_auroc.png)
5. **The "Adam Reversal" on Batch Size & Sharpness (Part 3):** Contrary to the classical large-batch sharpness hypothesis (Keskar et al., 2017), **larger Adam batches converge to flatter minima** while **smaller Adam batches converge to sharper minima**, with minimal impact on test accuracy. Furthermore, Hessian trace sharpness does not strongly predict the generalization gap for either SGD with Momentum ($r = -0.24, p = 0.450$) or Adam ($r = -0.52, p = 0.086$).
![Batch Size & Sharpness](results_plots_and_csvs/plots_batch_ablation/batch_1_metrics_vs_batch_size.png)
---

## Experimental Setup

### Dataset & Debiasing Pipeline
* **Dataset:** [`TheKernel01/Tiny-GenImage`](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) (35k total images: 28k train, 7k validation; real images from ImageNet, fake images from 7 generators at 2k each).
* **Balancing:** 50/50 balanced binary splits (Real vs. Target Generator) across Train, Validation, and Test.
* **Shortcut Mitigation:** Filtered for JPEG format and resolution consistency, then standardized via aspect-ratio-preserving `Resize(128)` → `JPEGCompress(96)` → `Crop(128)` (random crop + horizontal flip for training; center crop for evaluation) to prevent aspect-ratio and compression shortcuts.

### Model & Training
* **Architecture:** Pretrained **ResNet-18**, fine-tuned with Automatic Mixed Precision (AMP) and RAM-cached normalized tensors.
* **Part 1 (Optimizer Grid):** 5 optimizers (`SGD`, `SGD+Momentum`, `SGD+NAG`, `RMSprop`, `Adam`) × 3 learning rates × 3 seeds, trained for 10 epochs at batch size 64.
* **Part 2 (Cross-Generator Generalization):** Best learning rate per optimizer trained on Midjourney vs. Real, evaluated on 8 additional test subsets (`Midjourney JPEG-75`, `Midjourney Raw_Bias`, `ADM`, `BigGAN`, `GLIDE`, `SD15`, `VQDM`, `Wukong`).
* **Part 3 (Batch Size & Sharpness Ablation):** Best-LR `Adam` vs. `SGD+Momentum` across batch sizes `{32, 64, 256, 512}` with epoch counts scaled to hold total optimization steps consistent. Sharpness is measured via **Hutchinson's Hessian trace estimator**:
  $$\text{tr}(H) = \mathbb{E}[z^\top H z] \approx \frac{1}{m}\sum_{i=1}^{m} z_i^\top (H z_i)$$

---

## Why Larger Adam Batches Find Flatter Minima

Adam scales each parameter's step size by the inverse square root of the running second moment $\hat{v}_t$:
$$\theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

* **Small batch → High gradient variance → Inflated $\hat{v}_t$ → Smaller effective step size**, allowing Adam to settle inside narrow, sharp basins.
* **Large batch → Low gradient variance → Smaller $\hat{v}_t$ → Larger effective step size**, destabilizing narrow valleys and pushing Adam toward flatter regions.
* In contrast, unpreconditioned **SGD** uses mini-batch noise directly to escape sharp minima.

## Local Setup:
git clone [https://github.com/Mzhu204/Real-vs-Fake-An-Exploration-of-Optimizer-Behavior-and-Generalization-in-AI-Image-Detection.git](https://github.com/YOUR_USERNAME/YOUR_REPO.git)
cd YOUR_REPO
pip install -r requirements.txt
python -m src.train_optim_study

(if using a local NVIDIA GPU, install the CUDA-enabled torch and torchvision wheels from pytorch.org first)

## On Google Colab:
Pytorch and standard scientific libraries are pre-installed with CUDA on Colab, so only datasets is needed:
!git clone [https://github.com/Mzhu204/Real-vs-Fake-An-Exploration-of-Optimizer-Behavior-and-Generalization-in-AI-Image-Detection.git](https://github.com/YOUR_USERNAME/YOUR_REPO.git)
%cd YOUR_REPO
!pip install -q datasets
!python -m src.train_optim_study

## Execution Order

Run the following scripts in sequence from the repository root (`python -m src.<script_name>`). Helper modules (`DataLoading_AndPreproccesing.py`, `get_data.py`, `Retrieve_Images_From_HF.py`, `get_transform.py`) are imported automatically and do **not** need to be run directly.

0. **Dataset Metadata CSV (`<build_metadata.py>`, optional)**
   * Scans `Tiny-GenImage` image headers (`.format` and `.size`) to generate `tiny_genimage_metadata.csv`, which `get_data.py` reads for fast index filtering.
   * *Output:* `data/tiny_genimage_metadata.csv`.
   * *Skip this step* if the precomputed CSV is already in the repo, or if you use the direct Hugging Face `.filter()` pipeline instead.

1. **Part 1 — Optimizer Grid (`train_optim_study.py`)**
   * Trains the 5 optimizers × 3 learning rates × 3 seeds (Midjourney vs. Real, batch size 64, 10 epochs) and logs trajectories and checkpoints.
   * *Output:* `results/part1_summary.csv` and saved model checkpoints.

2. **Part 2 — Cross-Generator Evaluation (`eval_generalization.py`)**
   * Loads the best-LR checkpoints from Part 1 and evaluates them on the 8 out-of-distribution/shifted subsets.
   * *Output:* `results/part2_generalization.csv`.

3. **Part 3 — Batch Size & Sharpness Ablation (`run_batch_ablation.py`)**
   * Takes the best LRs for `Adam` and `SGD+Momentum`, sweeps batch sizes `{32, 64, 256, 512}` with step-matched epochs, and computes Hutchinson's Hessian trace.
   * *Output:* `results/part3_batch_ablation.csv`.

4. **Generate Figures (`plot_results.py`)**
   * Reads the CSV outputs from Steps 1–3 and regenerates all figures in `results/figures/`.

*(Tip: If you just want to smoke-test the pipeline without waiting on full GPU runs, enable `quick_test=True` in train_optim_study.py and test_generalization.py or run on a single seed first.)*

Approximate runtime for all the scripts with quick test = true is in total about 20-30 minutes. For the full run, approximately an 40 minutes-an hour. 
