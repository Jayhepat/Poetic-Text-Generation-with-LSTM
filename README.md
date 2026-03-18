# Poetic Text Generation using LSTM

A deep learning project that generates Shakespearean-style poetic text using a stacked LSTM neural network trained on character-level sequences.

## Demo Output

> *"the king of the world, and the sun of the state, and the sun of the world..."*

Generated at temperature 0.5 after 10 epochs of training.

## Model Architecture

- 2 stacked LSTM layers (256 → 128 units)
- Dropout regularization (0.2) after each LSTM layer
- Softmax output over character vocabulary
- Trained with EarlyStopping and ReduceLROnPlateau callbacks

## Training Loss

![Training Loss](training_loss.png)

## Getting Started

### Run in Google Colab (recommended)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/143iFB3bqNux4Ov2x9xII3qH1Pct1WdWf?usp=sharing)

### Run locally

pip install -r requirements.txt
jupyter notebook poetic_text_generation_lstm.ipynb

## How It Works

1. Loads Shakespeare text dataset (~700K characters)
2. Creates sliding window sequences of 40 characters
3. Trains a stacked LSTM to predict the next character
4. Generates text using temperature sampling to control creativity

| Temperature | Output style |
|---|---|
| 0.2 | Conservative, repetitive |
| 0.5 | Balanced, coherent |
| 1.0 | Creative, unpredictable |

## Tech Stack

Python · TensorFlow / Keras · NumPy · Matplotlib · Google Colab

## Author

**Jay Hepat** — VIT Bhopal  
GitHub: [Jayhepat](https://github.com/Jayhepat)
```

---

### 3️⃣ Your folder should look exactly like this before `git add .`
```
Poetic-Text-Generation-with-LSTM/
├── poetic_text_generation_lstm.ipynb   ← downloaded from Colab
├── README.md                           ← created above
├── requirements.txt                    ← created above
└── training_loss.png                   ← saved from Cell 6 in Colab