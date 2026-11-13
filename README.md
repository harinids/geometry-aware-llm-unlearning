# Geometry-Aware Unlearning for Language Models
### Less Damage per Unit of Forgetting by Projecting Out Retain-Gradient Directions

[![Research](https://img.shields.io/badge/Research-Machine%20Unlearning-blue)]()
[![Domain](https://img.shields.io/badge/Domain-Large%20Language%20Models-purple)]()
[![Framework](https://img.shields.io/badge/Framework-PyTorch-orange)]()
[![Method](https://img.shields.io/badge/Method-Gradient%20Projection-green)]()

## Overview

Machine unlearning enables Large Language Models (LLMs) to remove specific information from their learned knowledge without retraining the entire model from scratch. However, conventional gradient-based unlearning methods often damage information that the model is supposed to retain.

This project introduces **Geometry-Aware Unlearning**, a gradient-projection-based approach designed to reduce retain-set damage during sequential machine unlearning.

Instead of introducing another loss penalty, the proposed method modifies the direction of the forgetting update by projecting out the dominant gradient directions associated with retained information.

The approach combines:

- Retain-gradient subspace projection
- Elastic Weight Consolidation (EWC)
- PID-based feedback control
- Circuit-breaker-based protection
- Sequential unlearning with damage-based stopping criteria

The method is evaluated against established unlearning baselines at equivalent forgetting levels to ensure a fair comparison.

## Research Objective

The primary objective is to reduce the damage caused to retained knowledge while progressively removing targeted information from a language model.

Specifically, this research investigates:

1. Can retain-gradient projection reduce collateral damage during unlearning?
2. Does projecting away retain-sensitive directions improve retention compared with conventional gradient-based methods?
3. Does the proposed method outperform random-subspace projection?
4. How does the approach perform across different model architectures and datasets?
5. What are the limitations of geometry-aware projection under sequential forgetting requests?

## Proposed Methodology

### 1. Retain-Gradient Subspace Construction

At the beginning of every unlearning round, gradients are computed using a sample of 16 retained examples.

These individual gradients are stacked into a gradient matrix:

- Retain examples (m): 16
- Retain subspace dimensions (k): 10
- Subspace computation: Singular Value Decomposition (SVD)

The top 10 right singular vectors represent the dominant directions associated with retaining previously learned information.

### 2. Gradient Projection

The forgetting gradient is projected away from the identified retain-gradient subspace.

The projection matrix is:

\[
P = I-UU^T
\]

Where:

- \(I\) represents the identity matrix.
- \(U\) represents the orthonormal basis of retain-gradient directions.
- \(P\) removes the components aligned with the retain subspace.

The projected forgetting gradient is:

\[
g_{\text{projected}} = Pg_{\text{combined}}
\]

This reduces interference with the information represented by the selected retain-gradient directions.

### 3. Elastic Weight Consolidation (EWC)

EWC provides an additional mechanism for protecting important model parameters.

An online Fisher Information estimate is calculated using 200 retain examples. The resulting regularization penalty discourages significant changes to parameters considered important for retained knowledge.

### 4. Feedback Controller and Circuit Breaker

The proposed framework incorporates additional safety mechanisms:

- **PID Controller:** Dynamically adjusts EWC regularization based on measured retain drift.
- **Circuit Breaker:** Checks retain loss every 25 optimizer steps and increases protection when the loss exceeds the specified threshold.
- **Stopping Criteria:** Stops unlearning when retain or held-out perplexity exceeds three times its original value.

### 5. Sequential Unlearning

The forget dataset is divided into eight sequential requests, each containing 25 examples.

Each request undergoes up to five unlearning rounds, with evaluation performed after processing the requests.

The retain-gradient subspace is recomputed at the beginning of every round to adapt to changes in model parameters.

## Experimental Setup

### Models

| Model | Parameters | Purpose |
|---|---:|---|
| GPT-2 | 125M | Initial experiments and ablation studies |
| Qwen2.5-0.5B | 0.5B | Primary experimental evaluation |
| Qwen2.5-1.5B | 1.5B | Model-scale evaluation |

### Datasets

| Dataset | Purpose |
|---|---|
| TOFU – forget10 | Forget dataset |
| TOFU – retain90 | Retain dataset |
| TOFU – real-authors holdout | Held-out evaluation |
| HateXplain | Additional unlearning evaluation |
| WikiText-2 | General language-model utility evaluation |

### Baseline Methods

The proposed method is compared against:

1. **Gradient Ascent (GA):** Maximizes the language-modeling loss on forget examples.
2. **Negative Preference Optimization (NPO):** Uses a preference-based objective for unlearning.
3. **Gradient Difference (GradDiff):** Combines forgetting and retention objectives.
4. **Representation Misdirection for Unlearning (RMU):** Steers internal representations toward predefined targets.
5. **GA + EWC:** Combines gradient ascent with elastic weight consolidation.
6. **Random Subspace Control:** Replaces the retain-gradient subspace with a random orthonormal subspace of the same dimensionality.

## Technical Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Model Architecture | GPT-2, Qwen2.5 |
| Parameter-Efficient Fine-Tuning | LoRA |
| Optimization | AdamW |
| Gradient Analysis | Singular Value Decomposition (SVD) |
| Regularization | Elastic Weight Consolidation |
| Evaluation | Perplexity, Exact Match |
| Experimental Environment | Kaggle Notebooks |
| GPU | NVIDIA Tesla T4 |

## Evaluation Metrics

The experiments evaluate forgetting effectiveness and the preservation of retained knowledge.

**1. Forgetting Level (G)**

\[
G=\frac{PPL_{\text{forget},t}}{PPL_{\text{forget},0}}
\]

Measures the increase in forget-set perplexity relative to the model before unlearning.

**2. Retain Drift**

\[
D_R=\frac{PPL_{\text{retain},t}}{PPL_{\text{retain},0}}
\]

Measures the degradation in performance on retained information.

**3. Held-Out Drift**

\[
D_E=\frac{PPL_{\text{eval},t}}{PPL_{\text{eval},0}}
\]

Measures performance degradation on held-out data.

**4. Exact Match (EM)**

Generation-based exact-match evaluation is used to examine whether the model continues producing correct answers for retained examples while forgetting targeted information.

**Equal-Forgetting Evaluation:** Methods are compared at equivalent forgetting levels rather than simply after the same number of unlearning requests. This helps distinguish genuine retention improvements from methods that achieve less forgetting.

## Experimental Results

### Qwen2.5-0.5B

The following results represent retain perplexity drift at equivalent forgetting levels.

| Method | G = 5 | G = 10 |
|---|---:|---:|
| Geometry (Proposed) | **1.79×** | **2.48×** |
| GA + EWC | 3.87× | 6.52× |
| NPO | 4.08× | 6.79× |
| GradDiff + EWC | 2.14× | 3.81× |
| Random Subspace | 4.36× | 7.62× |

**Key Findings**

- At G = 5, Geometry achieves 1.79× retain drift compared with 3.87× for GA + EWC.
- At G = 10, Geometry achieves 2.48× retain drift compared with 6.52× for GA + EWC.
- Geometry reduces retain drift by approximately 62% compared with GA + EWC at G = 10.
- Random-subspace projection does not provide the same benefit, demonstrating the importance of the selected retain-gradient directions.

### Additional Evaluation

The experiments also demonstrate:

- Consistent improvements in retain-set preservation on GPT-2.
- Similar retain-drift improvements on Qwen2.5-1.5B.
- Additional evaluation using HateXplain.
- Five retain-gradient directions capture most of the observed benefit in GPT-2 ablation experiments.

**Important:** The improvement is primarily observed in retain-set damage. Held-out perplexity does not consistently improve over gradient ascent.

## Limitations

The proposed approach has several limitations:

- **Partial Selectivity:** Retained information can still be affected during forgetting.
- **Held-Out Performance:** Improvements in retain perplexity do not guarantee improvements in held-out performance.
- **Late-Request Instability:** Higher learning rates can cause instability during the final unlearning request.
- **Model Scale:** Experiments cover models up to 1.5B parameters.
- **Optimizer Limitations:** The theoretical guarantees concern projected gradients and do not generally transfer directly to AdamW parameter updates.
- **Evaluation Scope:** Standard TOFU Forget Quality and Model Utility metrics were not computed.

The method should therefore be understood as an approach to reducing retain-set damage, not as a guarantee of stable or fully selective unlearning.

## Repository Structure

```text
geometry-aware-unlearning/
│
├── README.md
│
├── configs/
│   └── experiment_config.yaml
│
├── data/
│   ├── tofu/
│   ├── hatexplain/
│   └── wikitext/
│
├── src/
│   ├── models/
│   ├── unlearning/
│   │   ├── geometry_projection.py
│   │   ├── gradient_ascent.py
│   │   ├── gradient_difference.py
│   │   ├── npo.py
│   │   └── rmu.py
│   │
│   ├── regularization/
│   │   ├── ewc.py
│   │   └── pid_controller.py
│   │
│   ├── safety/
│   │   ├── circuit_breaker.py
│   │   └── stopping_criteria.py
│   │
│   └── evaluation/
│       ├── perplexity.py
│       ├── exact_match.py
│       └── equal_forgetting.py
│
├── experiments/
│   ├── gpt2/
│   ├── qwen2.5_0.5b/
│   ├── qwen2.5_1.5b/
│   └── hatexplain/
│
├── results/
│   ├── tables/
│   └── figures/
│
├── notebooks/
│
└── requirements.txt
```

*Note: This is the suggested repository organization. Adapt it to the actual implementation and available files.*

## Installation

Clone the repository:

```bash
git clone https://github.com/<username>/geometry-aware-unlearning.git

cd geometry-aware-unlearning
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Reproducibility

The main experimental configuration includes:

| Parameter | Setting |
|---|---|
| Optimizer | AdamW |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Batch size | 4 |
| Maximum sequence length | 256 |
| Retain examples per round | 16 |
| Retain subspace dimension | 10 |
| Fisher estimation samples | 200 |
| Gradient clipping | 1.0 |
| Sequential requests | 8 |
| Forget examples per request | 25 |
| Random seeds | 42, 123, 7 |

The Qwen2.5-0.5B Geometry experiments use learning rates of 6e-6 and 8e-6. Other configurations are model- and method-specific.

## Future Work

Potential research directions include:

- Extending experiments to larger language models.
- Improving stability during late-stage unlearning requests.
- Evaluating standard TOFU and MUSE benchmarks.
- Investigating relearning attacks.
- Extending theoretical analysis to held-out data.
- Studying the interaction between gradient projection and adaptive optimizers.

## Research Contribution

This project investigates a geometry-aware approach to sequential machine unlearning by protecting dominant retain-gradient directions during forgetting updates.

Its central contribution is demonstrating that the direction of an optimization update can be modified to reduce retain-set damage without relying exclusively on additional loss-based regularization.

The experimental findings highlight the potential of gradient geometry as a mechanism for reducing interference during machine unlearning, while also identifying important limitations in selectivity, stability, and generalization.

## References

1. Maini et al. (2024). [TOFU: A Task of Fictitious Unlearning for LLMs](https://arxiv.org/abs/2401.06121).
2. Zhang et al. (2024). [Negative Preference Optimization](https://arxiv.org/abs/2404.05868).
3. Hu et al. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
4. Kirkpatrick et al. (2017). [Overcoming Catastrophic Forgetting in Neural Networks](https://doi.org/10.1073/pnas.1611835114).
5. Farajtabar et al. (2020). [Orthogonal Gradient Descent for Continual Learning](https://proceedings.mlr.press/v108/farajtabar20a.html).
6. Mathew et al. (2021). [HateXplain](https://doi.org/10.1609/aaai.v35i17.17745).
7. Qwen Team (2024). [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115).

---

**Research Focus:** Machine Unlearning | Large Language Models | Gradient Projection | Continual Learning | Parameter-Efficient Fine-Tuning
