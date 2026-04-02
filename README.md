# Math4AI Capstone: From Linear Scores to a Single Hidden Layer

A mathematical study comparing multiclass softmax regression against a one-hidden-layer neural network, implemented from scratch in NumPy.

**Central question:** When does a one-hidden-layer nonlinear classifier genuinely improve on a linear decision rule, and when is additional model complexity unnecessary?

## Team

- Fatima Alibabayeva: Core models, math utilities, background section
- Shahin Safarli: Optimizers, training loop, plotting, methods section, slides
- Gulnisa Abdurahmanli: Sanity checks, experiments, digits benchmark, figures
- Fidan Baghirova: Ablation studies, Track A (PCA/SVD), discussion, README

## Project Structure

```
math4ai-capstone-team1/
  starter_pack/
    data/                  # Provided datasets (.npz files)
    src/                   # All model and experiment code
      utils.py             # Stable softmax, cross-entropy, metrics
      models.py            # SoftmaxRegression and NeuralNetwork classes
      optimizers.py        # SGD, Momentum, Adam implementations
      train.py             # Mini-batch training loop with checkpointing
      plotting.py          # Decision boundary and training curve plots
      config.py            # Path configuration
      run_sanity_checks.py # Gradient checks, probability sums, NaN detection
      run_synthetic.py     # Linear Gaussian and Moons experiments
      run_digits.py        # Digits benchmark with repeated-seed evaluation
      run_ablations.py     # Capacity ablation, optimizer study, failure case
      run_track_a.py       # Track A: PCA/SVD analysis
      run_all.py           # Master script to run everything
    figures/               # Generated plots
    results/               # Saved numeric results
    scripts/               # Data generation scripts (provided)
    report/                # LaTeX report template
    slides/                # Presentation materials
  requirements.txt
  .gitignore
```

## Setup

```bash
# Clone the repository
git clone <repo-url>
cd math4ai-capstone-team1

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

## Reproducing Experiments

Run all experiments at once (takes approximately 2 minutes):

```bash
python starter_pack/src/run_all.py
```

Or run individual experiments:

```bash
# 1. Sanity checks (gradient verification, probability sums, NaN detection)
python starter_pack/src/run_sanity_checks.py

# 2. Synthetic dataset experiments (Gaussian blobs + moons)
python starter_pack/src/run_synthetic.py

# 3. Digits benchmark with repeated-seed evaluation
python starter_pack/src/run_digits.py

# 4. Ablation studies (capacity, optimizer comparison, failure case)
python starter_pack/src/run_ablations.py

# 5. Track A: PCA/SVD analysis
python starter_pack/src/run_track_a.py
```

All figures are saved to `starter_pack/figures/` and numeric results to `starter_pack/results/`.

## Implementation Details

Everything is implemented from scratch using only NumPy. No ML frameworks (PyTorch, TensorFlow, scikit-learn model classes) are used for the core methods.

### Models
- **Softmax Regression**: Linear classifier with softmax output. Trained with SGD (lr=0.05).
- **Neural Network**: One hidden layer with tanh activation, softmax output. Default hidden width 32, trained with Adam (lr=0.001).

### Protocol
- L2 regularization (lambda=1e-4) for both models
- Mini-batch size 64, up to 200 epochs (digits) / 500 epochs (synthetic)
- Best validation cross-entropy checkpoint for digits
- 5-seed repeated evaluation with 95% confidence intervals (t-distribution)

### Advanced Track
Track A (PCA/SVD): Scree plot, 2-D projection, softmax comparison at PCA dimensions {10, 20, 40}.

## Key Results

| Model | Digits Test Accuracy | Digits Test CE |
|-------|---------------------|----------------|
| Softmax Regression | 0.9386 +/- 0.0018 | 0.2693 +/- 0.0004 |
| Neural Network (h=32) | 0.9560 +/- 0.0094 | 0.1572 +/- 0.0157 |

The neural network provides a meaningful improvement on the digits benchmark, while on the linearly separable Gaussian task both models perform comparably, confirming that additional complexity is not always justified.
