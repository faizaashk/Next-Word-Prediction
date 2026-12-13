# Next Word Prediction using RNN and LSTM

An NLP project exploring recurrent neural networks for next-word prediction, with a Streamlit application powered by a trained LSTM model.

## Project Overview

The goal of this project is to build a language model that learns patterns in text and predicts a likely next word from a given sequence.

I created implementations for both **RNN** and **LSTM** model approaches. However, I could not complete training the RNN model because its computational requirements exceeded the resources available on my device.

I therefore focused on the LSTM approach and adjusted selected model and training parameters to fit my device's computational capabilities. With these adjustments, I was able to train the LSTM model and use it in the prediction application.

**Model status:** The RNN implementation was created but not fully trained. The LSTM model is the trained model used by the application.

## Model Approaches

### Recurrent Neural Network (RNN)

I implemented an RNN model to explore sequential text processing. Training could not be completed within the available compute and device constraints. The RNN implementation remains part of the project work for reference and future experimentation.

### Long Short-Term Memory (LSTM)

I developed an LSTM model as the practical trained model for this project. LSTM networks use gating mechanisms to retain relevant information across a sequence.

To make training feasible on my device, I adjusted selected model/training parameters to work within the available hardware resources. I then trained the LSTM model and saved the model and tokenizer for use in the application.

## Streamlit Application

The Streamlit app provides an interface for entering a starting phrase and obtaining predictions from the trained LSTM model. The application uses the saved tokenizer to convert text into token sequences and passes the prepared sequence to the model.

If iterative generation is enabled in the current app version, each predicted word is appended to the input and passed through the model again to generate a longer continuation. Output quality depends on the training data and model and is not guaranteed to be grammatically or factually correct.

## Repository Structure

```text
Next_word_pred/
├── app/
│   └── app.py
├── model/
│   ├── lstm_model.h5
│   └── tokenizer_config.pkl
├── notebooks/
│   └── model_creation.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Run Locally

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd Next_word_pred
```

### 2. Create and activate a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch Streamlit

```bash
streamlit run app/app.py
```

Ensure the paths in `app/app.py` point to the model files in the `model/` directory. The model and tokenizer must be from the same training run.

## Model Artifacts

- `lstm_model.h5` — trained Keras LSTM model.
- `tokenizer_config.pkl` — tokenizer configuration used to convert text into token sequences.

If the model file exceeds GitHub's regular file-size limits, use Git LFS or host the model artifact separately and document how to obtain it. Do not commit datasets unless their licence permits redistribution and they are needed in the repository.

## Technologies

- Python
- TensorFlow / Keras
- NumPy
- Streamlit
- Jupyter Notebook

## Limitations and Future Work

- The RNN implementation was not fully trained because of device and compute constraints.
- The LSTM training configuration was adjusted to fit the available device resources.
- Prediction quality depends on the training corpus and model configuration.
- Future work could include training the RNN when more compute is available, comparing both architectures under the same conditions, evaluating prediction quality, and experimenting with larger or more diverse datasets.

## Author

Add your name, GitHub profile, and dataset/source acknowledgements here before publishing.
