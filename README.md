# AG News Text Classification with Encoder-Only Transformer

## Overview

This project implements a text classification model based on an encoder-only Transformer architecture. The model is trained and evaluated on the AG News dataset, which contains news articles categorized into four classes: World, Sports, Business, and Science/Technology.

The implementation uses PyTorch and HuggingFace's Transformers library for tokenization.

## Features

- Custom PyTorch dataset wrapping the HuggingFace AG News dataset  
- Encoder-only Transformer model with positional encoding  
- Training loop with Adam optimizer and learning rate scheduler  
- Evaluation function reporting loss and accuracy  
- Script for inference on custom text input  
- Modular code structure for clarity and reusability

## Requirements

- Python 3.8+  
- PyTorch  
- Transformers  
- Datasets  
- Matplotlib (for plotting training curves)

Install dependencies with:

```bash
pip install torch transformers datasets matplotlib
```
## Usage
### Training
Run the training script to train the model:
```
python train.py
```
The script trains the model for 20 epochs, printing training and test loss and accuracy per epoch. Training curves are plotted at the end.

## Inference
Use the inference script to classify custom text inputs:
```
python inference.py --text "Your input text here."
```
The script outputs the predicted class and probability.

Project Structure
- dataset.py — Dataset loading and processing
- models.py — Transformer model definition
- utils.py — Tokenizer and utility functions
- train.py — Training and evaluation loops
- inference.py — Script for model inference on new texts