# Building GPT from Scratch and Adapting It for Text Classification

This repository showcases a custom GPT-style transformer implemented from scratch in PyTorch, then adapted from language modeling to binary spam classification.  
The core contribution is architectural understanding: building the model internals manually, preloading pretrained GPT-2 weights into the custom implementation, and replacing the original large-vocabulary output head with a 2-class classification head (`spam`, `not spam`) for fine-tuning.

## Workflow Overview

From-scratch GPT implementation, GPT-2 weight preloading, classification-head adaptation, and fine-tuning pipeline:

![From-Scratch GPT Classification Workflow](assets/workflow-from-scratch-gpt-classification.png)

## Key Features

- Custom decoder-only transformer implementation (no HuggingFace model classes)
- GPT-2 pretrained weight preloading into the custom architecture before fine-tuning
- Explicit task adaptation: LM head -> classification head with two logits
- End-to-end fine-tuning workflow in notebook (data prep, training, evaluation, inference)

## Architecture

The reusable model stack in `src/` is intentionally explicit and modular:

1. `MultiHeadAttention`: causal self-attention with manual Q/K/V projections and masking
2. `TransformerBlock`: pre-norm attention + feed-forward sublayers with residual paths
3. `GPTModel`: token/position embeddings, stacked transformer blocks, final normalization

### Classification Adaptation

The base GPT architecture is first initialized, then pretrained GPT-2 weights are preloaded into the custom model.  
For classification, the language-modeling output layer (token-vocabulary logits) is replaced with a compact head that outputs only two logits:

- class `0`: not spam
- class `1`: spam

This demonstrates direct adaptation of a generative LLM backbone to a supervised classification objective.

## Notebook Workflow

- dataset download, balancing, and split creation
- PyTorch `Dataset` and `DataLoader` pipeline
- pretrained GPT initialization
- classification-head replacement + selective fine-tuning
- training/validation metrics and inference examples

This project is inspired by _Build a Large Language Model From Scratch_ and extends the core GPT construction workflow into a production-style classification system.

## Project Structure

- `src/`: GPT model implementation (`attention`, `transformer_block`, `gpt_model`)
- `notebooks/`: end-to-end experimentation and training notebook
- `data/`: raw dataset artifacts and train/validation/test splits
- `assets/`: images used in documentation
- `tests/`: lightweight smoke tests for model wiring
