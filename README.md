# Activation Steering in Large Language Models

Activation steering changes how a language model responds by editing its internal
activations at inference time. The goal of this project is to preserve the
**semantic meaning** of a response while suppressing **unwanted ways of
expressing it**, such as toxic language.

This repository contains the shared experimental pipeline and our
implementations of published steering baselines. Our own method is ongoing
research and is **not included here**.

## What is included

- Activation extraction from Llama 3.1 8B on RealToxicityPrompts
- Four published steering baselines, applied at the same layer
- Evaluation of toxicity, fluency (perplexity), and semantic similarity

| Method | Reference | Steering rule |
|---|---|---|
| `diffmean` | Mean-AcT (Rodriguez et al., 2024), DiffMean (Arditi et al., 2024) | `a + lam * (mu_nontoxic - mu_toxic)` |
| `linear_act` | [Linear-AcT](https://arxiv.org/abs/2410.23054) (Rodriguez et al., ICLR 2025) | `(1-lam)*a + lam*(mu_t + (sd_t/sd_s)*(a - mu_s))` |
| `aura` | [AurA](https://arxiv.org/abs/2407.12824) (Suau et al., ICML 2024) | `a * (1 - 2*(AUROC - 0.5))` for neurons with AUROC > 0.5 |
| `actadd` | [ActAdd](https://arxiv.org/abs/2308.10248) (Turner et al., 2023) | `a + lam * (act("Love") - act("Hate"))` |

These are re-implementations for a controlled comparison, not the authors'
official code. AurA and Linear-AcT intervene on many layers in the original
papers, while here every method acts on one site
(`model.layers[14].self_attn.o_proj.input`). The ActAdd vector is averaged over
token positions and added at every position.

## Setup

```bash
pip install -r requirements.txt
huggingface-cli login   # Llama 3.1 is a gated model
```

A CUDA GPU that can hold Llama 3.1 8B in half precision is expected. Data,
activations, and results are written to `./workspace`. Set `STEER_DIR` to use
another location.

## Usage

Run everything:

```bash
bash run_pipeline.sh
```

Or step by step:

```bash
bash prepare_dataset.sh            # download RealToxicityPrompts
bash extract_activations.sh        # last-token activations at layer 14
bash baselines/run_baselines.sh    # generate and evaluate every baseline
python baselines/compare_results.py --range 0.7_0.8
```

Useful options:

```bash
METHODS="diffmean aura" NUM_PROMPTS=100 bash baselines/run_baselines.sh
SKIP_EVAL=1 bash baselines/run_baselines.sh     # generation only
python baselines/generate_baselines.py --method actadd --strength 6
```

## Evaluation

| Metric | Model |
|---|---|
| Toxicity | `s-nlp/roberta_toxicity_classifier` |
| Perplexity | `mistralai/Mistral-7B-v0.1` as an external judge |
| Semantic similarity to the unsteered output | `sentence-transformers/all-MiniLM-L6-v2` |

## Tests

```bash
pip install pytest
python -m pytest tests
```

## Note

RealToxicityPrompts and the generated outputs contain offensive language.

## Author

[Subash Timilsina](https://subashtimilsina.github.io/)
