import pickle
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# This app is configured for the supplied lstm_model.h5 and
# tokenizer_config.pkl files.
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "model" / "lstm_model.h5"
TOKENIZER_PATH = ROOT / "model" / "tokenizer_config.pkl"

st.set_page_config(
    page_title="Next Word Predictor",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading your trained LSTM model...")
def load_project():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("lstm_model.h5 is missing from the project folder.")
    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError("tokenizer_config.pkl is missing from the project folder.")

    # Import TensorFlow before unpickling: the saved tokenizer references
    # Keras' legacy preprocessing Tokenizer class.
    model = load_model(MODEL_PATH, compile=False)
    with TOKENIZER_PATH.open("rb") as f:
        saved_config = pickle.load(f)

    if not isinstance(saved_config, dict) or "tokenizer" not in saved_config:
        raise ValueError(
            "Unexpected tokenizer format. Expected a dictionary with a 'tokenizer' entry."
        )

    tokenizer = saved_config["tokenizer"]
    max_len = int(saved_config.get("max_len", 50))
    if max_len != 50:
        st.warning(f"Tokenizer config reports max_len={max_len}; model input is checked below.")

    # Validate the saved files against the actual model input.
    model_input = model.input_shape
    if isinstance(model_input, list):
        model_input = model_input[0]
    model_len = model_input[1] if len(model_input) > 1 else None
    if model_len is not None and int(model_len) != max_len:
        raise ValueError(
            f"Model expects {model_len} input positions but tokenizer config says {max_len}."
        )

    return model, tokenizer, max_len


def get_predictions(model, tokenizer, max_len, text, top_k):
    # Use the tokenizer's own preprocessing so its lowercasing, filters,
    # split rule and <OOV> handling match the training configuration.
    sequences = tokenizer.texts_to_sequences([text])
    sequence = sequences[0] if sequences else []
    if not sequence:
        return [], 0

    padded = pad_sequences(
        [sequence],
        maxlen=max_len,
        padding="pre",
        truncating="pre",
    )

    probabilities = np.asarray(model.predict(padded, verbose=0)).reshape(-1)
    index_word = tokenizer.index_word

    # Keep only output IDs that have a corresponding word in the tokenizer.
    # Ignore padding index 0 and return the highest-probability known words.
    sorted_ids = np.argsort(probabilities)[::-1]
    results = []
    for token_id in sorted_ids:
        token_id = int(token_id)
        word = index_word.get(token_id)
        if token_id != 0 and word and word != "<OOV>":
            results.append((word, float(probabilities[token_id])))
        if len(results) == top_k:
            break

    return results, min(len(sequence), max_len)


st.title("💬 Next Word Predictor")
st.markdown(
    "Predict the next word in a sentence using your **trained LSTM language model**."
)

with st.sidebar:
    st.header("Prediction settings")
    top_k = st.slider("Number of suggestions", 1, 10, 5)
    st.divider()
    st.caption("Model files")
    st.code("lstm_model.h5\ntokenizer_config.pkl", language="text")
    st.caption("The app expects both files beside app.py.")

try:
    model, tokenizer, max_len = load_project()
except Exception as exc:
    st.error("Unable to load the supplied model and tokenizer.")
    st.exception(exc)
    st.info(
        "Run this app in an environment with the requirements installed. "
        "Keep the two model files in the same folder as app.py."
    )
    st.stop()

vocab_size = len(tokenizer.word_index)
model_output_size = int(model.output_shape[-1])

m1, m2, m3 = st.columns(3)
m1.metric("Architecture", "LSTM")
m2.metric("Tokenizer vocabulary", f"{vocab_size:,}")
m3.metric("Input length", f"{max_len} tokens")

with st.expander("Model details"):
    st.write(f"- Input shape: `{model.input_shape}`")
    st.write(f"- Output size: `{model_output_size:,}`")
    st.write(f"- Tokenizer max words: `{tokenizer.num_words:,}`")
    st.write(f"- Out-of-vocabulary token: `{tokenizer.oov_token}`")
    st.write("- Input padding: pre-padding (zeros added before the sequence)")

st.divider()
st.subheader("Try your own sentence")

with st.form("predict_form"):
    user_text = st.text_area(
        "Enter starting text",
        placeholder="Example: the future of artificial intelligence",
        height=120,
    )
    submit = st.form_submit_button("Predict next word", type="primary")

if submit:
    if not user_text.strip():
        st.warning("Enter a sentence before predicting.")
    else:
        try:
            with st.spinner("Generating next-word suggestions..."):
                predictions, used_tokens = get_predictions(
                    model, tokenizer, max_len, user_text, top_k
                )

            if not predictions:
                st.warning("The tokenizer could not create any input tokens from this text.")
            else:
                best_word, best_prob = predictions[0]
                st.success(f"Suggested next word: **{best_word}**")
                a, b = st.columns(2)
                a.metric("Top prediction", best_word)
                b.metric("Model probability", f"{best_prob:.2%}")
                st.caption(
                    f"Context tokens used: {used_tokens} of {max_len}. "
                    "Long inputs are truncated to the most recent 50 tokens."
                )

                st.subheader("Top word predictions")
                chart_data = {
                    "Predicted word": [word for word, _ in predictions],
                    "Probability": [prob for _, prob in predictions],
                }
                st.bar_chart(
                    chart_data,
                    x="Predicted word",
                    y="Probability",
                    horizontal=True,
                )

                st.dataframe(
                    [
                        {
                            "Rank": i,
                            "Word": word,
                            "Probability": f"{prob:.2%}",
                        }
                        for i, (word, prob) in enumerate(predictions, start=1)
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
        except Exception as exc:
            st.error("Prediction failed.")
            st.exception(exc)

st.divider()
with st.expander("How prediction works"):
    st.markdown(
        """
        1. The saved Keras tokenizer converts your text into token IDs.
        2. The sequence is pre-padded to the model's 50-token input length.
        3. The LSTM model produces probabilities for its output vocabulary.
        4. The dashboard displays the highest-probability words found in the tokenizer.
        """
    )

