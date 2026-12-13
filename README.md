[readme_file.md](https://github.com/user-attachments/files/36291342/readme_file.md)
# LSTM Text Generation (Character-Level)

An educational NLP project that trains a character-level Long Short-Term Memory (LSTM) language model with TensorFlow/Keras. The model learns character-sequence patterns from an English text corpus and generates text one character at a time.

> **Important:** This is a character-level language model. It predicts the next character, not a complete word. Words and sentences are formed gradually as characters are generated.

## Contents
- [Overview](#overview)
- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Installation](#installation)
- [Training](#training)
- [Early stopping and checkpointing](#early-stopping-and-checkpointing)
- [Saving the vocabulary](#saving-the-vocabulary)
- [Using the saved model](#using-the-saved-model)
- [Evaluation](#evaluation)
- [Configuration](#configuration)
- [Limitations and future work](#limitations-and-future-work)

## Overview

The project demonstrates a basic language-modeling workflow:

1. Load an English text corpus.
2. Build a character vocabulary.
3. Convert characters into integer IDs.
4. Create overlapping input/target sequences.
5. Train an LSTM to predict the next character.
6. Monitor validation loss and save the best checkpoint.
7. Evaluate the model and generate sample text.

## How it works

### Character encoding

The code builds a vocabulary from the unique characters in the corpus:

```python
vocab = sorted(set(text))
```

It creates two mappings:
- `char_to_id`: character to integer ID.
- `id_to_char`: integer ID back to character.

The neural network receives integer IDs rather than raw text.

### Next-character training

With `SEQ_LENGTH = 100`, an input sequence contains 100 characters. The target sequence is the same text shifted one character to the right. The model learns to predict the next character at every position.

For a short example with sequence length 4:

| Input | Target |
|---|---|
| `ABCD` | `BCDE` |
| `BCDE` | `CDEF` |

### Text generation

The generator starts with a prompt, predicts a distribution over the next character, samples one character, appends it to the context, and repeats.

Temperature controls sampling:
- Lower temperature generally makes sampling more predictable.
- Higher temperature generally makes sampling more varied.

Temperature does not guarantee better text.

## Architecture

| Layer | Configuration | Purpose |
|---|---|---|
| Input | 100 integer IDs | Receives a character sequence |
| Embedding | 128 dimensions | Maps character IDs to dense vectors |
| LSTM | 256 units, `return_sequences=True` | Learns sequential patterns and returns an output at each time step |
| Dropout | 0.2 | Regularization during training |
| Dense | Vocabulary size | Produces next-character logits |

Training configuration:
- Optimizer: Adam, learning rate `0.001`
- Loss: Sparse categorical cross-entropy (`from_logits=True`)
- Metric: Sparse categorical accuracy

## Dataset

The supplied corpus contains 100,000 synthetically generated English passages. It covers broad themes such as education, technology, environment, research, community services, agriculture, and personal development.

**Dataset limitation:** The passages are generated from combinations of sentence patterns. Although the corpus has 100,000 records, its linguistic variety is limited compared with naturally written text. The model may learn recurring templates rather than broad language structure.

The training script expects:

```text
lstm_text_generation_100000.txt
```

Place the TXT file in the same directory as `train_lstm_text_generation.py`, or update `DATA_PATH` in the script.

## Requirements

- Python 3.9 or newer recommended
- TensorFlow
- NumPy
- Matplotlib

Install dependencies:

```bash
pip install -r requirements.txt
```

TensorFlow compatibility depends on your Python version and operating system. If installation fails, consult the official TensorFlow installation instructions and select a compatible version.

## Installation

Clone your repository:

```bash
git clone https://github.com/YOUR-USERNAME/LSTM-Text-Generation.git
cd LSTM-Text-Generation
```

Replace the URL with your actual GitHub repository.

Create a virtual environment (recommended).

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

Place the dataset and training script in the same project directory.

## Training

Run:

```bash
python train_lstm_text_generation.py
```

The script loads the corpus, creates the vocabulary and sequences, builds the LSTM, trains it, evaluates it on validation data, saves a checkpoint and loss graph, and generates a sample continuation.

### Current data split

The original script uses a **90% training / 10% validation** split on the encoded character stream. It does not reserve an independent test set. Also, because the split is by character position, it can divide a passage at the split boundary.

For a more rigorous experiment, split complete passages into separate training, validation, and test sets (for example, 70/20/10) before creating sequences. Keep the test set untouched until final evaluation.

## Early stopping and checkpointing

The training script uses:

```python
tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)
```

Training monitors validation loss. If it fails to improve for three consecutive epochs, training stops. `restore_best_weights=True` restores the weights from the epoch with the lowest validation loss.

It also uses:

```python
tf.keras.callbacks.ModelCheckpoint(
    "best_lstm_text_generator.keras",
    monitor="val_loss",
    save_best_only=True
)
```

This saves the best model checkpoint according to validation loss. The `.keras` file stores the model architecture and learned weights.

## Saving the vocabulary

The original training script creates `vocab`, `char_to_id`, and `id_to_char` in memory. The vocabulary must be saved separately so the model can convert generated character IDs back into text.

Add this immediately after creating `vocab` in the training script:

```python
import json

with open("vocabulary.json", "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False)
```

If training has already finished and the exact original dataset is available, recreate the vocabulary with the same operation:

```python
import json

with open("lstm_text_generation_100000.txt", "r", encoding="utf-8") as f:
    text = f.read()

vocab = sorted(set(text))

with open("vocabulary.json", "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False)
```

The vocabulary must match the one used during training, including character ordering and preprocessing.

## Using the saved model

Keep these two files together:
- `best_lstm_text_generator.keras`
- `vocabulary.json`

Load them:

```python
import json
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model(
    "best_lstm_text_generator.keras"
)

with open("vocabulary.json", "r", encoding="utf-8") as f:
    vocab = json.load(f)

char_to_id = {char: i for i, char in enumerate(vocab)}
id_to_char = np.array(vocab)
```

Use the same `generate_text()` function from the training script. It relies on the loaded `model`, `char_to_id`, and `id_to_char`, and on the original `SEQ_LENGTH = 100`.

Example:

```python
print(
    generate_text(
        "Learning is a process",
        num_chars=500,
        temperature=0.8
    )
)
```

The output is stochastic, so repeated runs may produce different continuations.

## Evaluation

The script reports:
- **Validation loss:** prediction loss on held-out validation sequences.
- **Sparse categorical accuracy:** fraction of character predictions that exactly match the target character.
- **Perplexity:** `exp(validation_loss)`, a measure of predictive uncertainty.

It saves `training_loss.png`, which plots training and validation loss.

For a text-generation task, numerical metrics are not enough. Inspect samples for readability, repetition, spelling, and whether the model is reproducing training templates.

## Configuration

The main settings in `train_lstm_text_generation.py` are:

| Setting | Default | Meaning |
|---|---:|---|
| `SEQ_LENGTH` | 100 | Input characters per sequence |
| `BATCH_SIZE` | 128 | Sequences per training batch |
| `EPOCHS` | 15 | Maximum epochs |
| `EMBEDDING_DIM` | 128 | Embedding vector size |
| `LSTM_UNITS` | 256 | LSTM units |
| Dropout | 0.2 | Dropout rate |
| Learning rate | 0.001 | Adam learning rate |

Record configuration changes when comparing experiments.

## Limitations and future work

Current limitations:
- Character-level prediction, not next-word prediction.
- The model may produce misspelled or incomplete words.
- The synthetic corpus has recurring templates and limited linguistic diversity.
- The original split is by character stream, not by complete passage.
- The original script has no independent test set.
- Character accuracy does not measure sentence meaning or overall text quality.

Possible improvements:
1. Train on a larger naturally written corpus that you have permission to use.
2. Split by complete passages into training, validation, and test sets.
3. Build a word-level LSTM and compare it with this character-level model.
4. Compare LSTM, GRU, and Transformer decoder models.
5. Experiment with sequence length, embedding size, and model size.
6. Evaluate generated samples with quantitative metrics and human inspection.

## Acknowledgement

An educational NLP and deep-learning project implemented with Python and TensorFlow/Keras.
