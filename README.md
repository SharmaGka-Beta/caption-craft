# Image Caption Generator

An image captioning project built using **PyTorch**, combining a ResNet-based visual encoder from scratch for image recognition and a custom decoder only transformer to generate natural-language descriptions of images.

## Overview

The model takes an image as input, extracts visual features using a ResNet encoder, and uses a Transformer decoder to generate a sequence of words describing the image.

The project is implemented from scratch and is trained on part of the COCO Dataset.

## Architecture

- **Visual Encoder:** Custom ResNet Architecture(based on ResNet20)
- **Feature Processing:** Adaptive average pooling and linear projection
- **Text Embeddings:** SentencePiece BPE tokenizer with positional encodings
- **Decoder:** Custom Transformer decoder with multi-head self-attention, cross-attention, and feed-forward layers
- **Output:** Linear projection to vocabulary logits

## Dataset

Trained and evaluated using the MS COCO captions dataset.

Each image has multiple human-written reference captions.

## Current Results

| Metric | Result v1 | Result with Dropout |
|---|---|---:|
| Test Loss | 2.7871 | 2.7645 |
| Token Accuracy | 45.02% | 45.42% |
| Best Validation Loss | 2.7842 | 2.7711 |
| BLEU-4 Score | 13.02 | 12.81 |

*Results from the current baseline model.*

## Technologies Used

- Python
- PyTorch
- Hugging Face Datasets
- SentencePiece
- NumPy
- Pillow

## Project Structure

```text
ImageCaptioner/
├── checkpoints/
├── data/
├── tokenizers/
├── dataset.py
├── preprocessing.py
├── resnet.py
├── embeddings.py
├── transformer.py
├── train.py
├── test.py
├── main.py
└── README.md
```

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/SharmaGka-Beta/caption-craft
cd ImageCaptioner
```

### 2. Install dependencies

The versions and packages may differ based on devices. Hence a requirements.txt file is not given. The packages mainly include the major machine learning and deep learning libraries including but not limited to pytorch, numpy, random, datasets etc.

### 3. Train the model

```bash
python main.py
```

The training was done on a Kaggle GPU due to a lack of compute but the architecture was the same.

## Observations

1. Without any regularization and dropout techniques, the model's validation loss reduced upto epoch 6. After this it started increasing steadily while the training loss kept reducing indicating overfitting.

2. After adding dropout and early stopping with a patience of 4, the best model was found at epoch 7. The dropout model improved the test loss but the BLEU-4 score took a slight dip.

## Future Improvements

- Implement dropout and additional regularization.
- Experiment with data augmentation.
- Implement BLEU and CIDEr evaluation metrics.
- Improve caption generation through inference and decoding strategies.
- Compare model performance across different architectures.

