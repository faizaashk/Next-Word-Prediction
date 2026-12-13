# Next Word Prediction using LSTM

A next-word prediction application built with Python, TensorFlow/Keras, and Streamlit. Enter a piece of text and the trained LSTM model predicts the most likely next word, along with its probability and a chart of the top word suggestions.

## Live Demo

Try the deployed application here:

**[Next Word Prediction – Streamlit App](https://next-word-prediction4.streamlit.app/)**

## Application Preview

### Prediction interface

![Next word prediction interface](<screenshots/Screenshot 2026-12-13 at 6.47.42 PM.png>)

### Additional application screenshot

![Application screenshot](<screenshots/Screenshot 2026-12-13 at 6.48.08 PM.png>)

## Features

- Accepts user-provided starting text.
- Predicts the most likely next word using a trained LSTM model.
- Displays the top prediction and its model probability.
- Shows a chart of the top word suggestions and their probabilities.
- Lets users adjust the number of suggestions.
- Deployed online using Streamlit Community Cloud.

## Technologies Used

- **Python** – application development
- **TensorFlow / Keras** – LSTM model development and prediction
- **NumPy** – numerical operations
- **Streamlit** – interactive web application
- **Jupyter Notebook** – model development and experimentation

## Project Structure

```text
Next_word_pred/
├── app/
│   └── app.py
├── model/
│   ├── lstm_model.h5
│   └── tokenizer_config.pkl
├── notebooks/
│   └── model_creation.ipynb
├── screenshots/
│   ├── Screenshot 2026-12-13 at 6.47.42 PM.png
│   └── Screenshot 2026-12-13 at 6.48.08 PM.png
├── .gitignore
├── README.md
└── requirements.txt
```

## How It Works

1. The user enters starting text in the Streamlit interface.
2. The text is converted into a sequence using the saved tokenizer.
3. The sequence is prepared to match the model's expected input length.
4. The trained LSTM model calculates probabilities for possible next words.
5. The app displays the highest-probability prediction and a chart of the top suggestions.

## Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/faizaashk/Next-Word-Prediction.git
   cd Next-Word-Prediction
   ```

2. Create and activate a virtual environment (optional but recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

   On Windows, activate it with:

   ```bash
   .venv\Scripts\activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the Streamlit application from the repository root:

   ```bash
   streamlit run app/app.py
   ```

## Model Files

The application uses the trained LSTM model (`lstm_model.h5`) and the saved tokenizer configuration (`tokenizer_config.pkl`) from the `model/` directory. Keep these files in that directory so the application can load them.

## Future Improvements

- Train and evaluate the model on a larger and more diverse text dataset.
- Improve prediction quality through model and hyperparameter experimentation.
- Extend the interface to generate longer text continuations.
- Evaluate predictions using suitable language-model metrics.

## Author

**Faiza Shaikh**

- GitHub: [faizaashk](https://github.com/faizaashk)
- Project Repository: [Next-Word-Prediction](https://github.com/faizaashk/Next-Word-Prediction)
- Live Application: [next-word-prediction4.streamlit.app](https://next-word-prediction4.streamlit.app/)
