from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mushroom_dl_model.keras"
SCALER_PATH = BASE_DIR / "mushroom_scaler.joblib"
LABEL_ENCODER_PATH = BASE_DIR / "mushroom_label_encoder.joblib"
METADATA_PATH = BASE_DIR / "model_metadata.json"

st.set_page_config(
    page_title="Neural Mushroom Classifier",
    page_icon="🍄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
:root {
    --page: #07120d;
    --panel: rgba(14, 35, 24, 0.88);
    --panel-strong: #10291c;
    --border: rgba(74, 222, 128, 0.20);
    --text: #f0fdf4;
    --muted: #a7c8b1;
    --green: #4ade80;
    --lime: #a3e635;
    --amber: #fbbf24;
    --red: #fb7185;
}

.stApp {
    background:
        radial-gradient(circle at 8% 5%, rgba(74, 222, 128, 0.14), transparent 28%),
        radial-gradient(circle at 92% 15%, rgba(163, 230, 53, 0.08), transparent 25%),
        radial-gradient(circle at 52% 95%, rgba(251, 191, 36, 0.06), transparent 30%),
        var(--page);
}

.block-container {
    max-width: 1450px;
    padding-top: 1.25rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: rgba(7, 18, 13, 0.78);
    backdrop-filter: blur(16px);
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(16, 41, 28, .98), rgba(7, 18, 13, .98));
    border-right: 1px solid var(--border);
}

h1, h2, h3, p, label {
    color: var(--text);
}

.hero {
    position: relative;
    overflow: hidden;
    padding: 2.5rem;
    border-radius: 28px;
    background:
        linear-gradient(135deg, rgba(74, 222, 128, .17), rgba(163, 230, 53, .08)),
        rgba(14, 35, 24, .86);
    border: 1px solid rgba(74, 222, 128, .24);
    box-shadow: 0 24px 65px rgba(0, 0, 0, .30);
    margin-bottom: 1.5rem;
}

.hero-badge {
    display: inline-flex;
    padding: .45rem .82rem;
    border-radius: 999px;
    background: rgba(74, 222, 128, .12);
    border: 1px solid rgba(74, 222, 128, .26);
    color: #bbf7d0;
    font-size: .76rem;
    font-weight: 850;
    letter-spacing: .09em;
    text-transform: uppercase;
    margin-bottom: 1rem;
}

.hero h1 {
    margin: 0;
    max-width: 950px;
    font-size: clamp(2.15rem, 5vw, 3.5rem);
    line-height: 1.05;
    font-weight: 900;
    background: linear-gradient(90deg, #f0fdf4, #86efac, #bef264);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.hero p {
    max-width: 860px;
    margin: 1rem 0 0;
    color: #b7d7c1;
    font-size: 1.02rem;
    line-height: 1.7;
}

.section-kicker {
    color: var(--green);
    font-size: .74rem;
    font-weight: 850;
    letter-spacing: .12em;
    text-transform: uppercase;
}

.section-title {
    color: var(--text);
    font-size: 1.4rem;
    font-weight: 850;
    margin-top: .2rem;
}

.section-copy {
    color: var(--muted);
    font-size: .9rem;
    margin: .3rem 0 1.1rem;
    line-height: 1.55;
}

.result-card {
    padding: 2.25rem 1.5rem;
    border-radius: 25px;
    text-align: center;
    background: linear-gradient(145deg, rgba(16, 41, 28, .98), rgba(10, 29, 19, .97));
    border: 1px solid var(--border);
    box-shadow: 0 24px 65px rgba(0, 0, 0, .30);
}

.result-card.edible {
    border-color: rgba(74, 222, 128, .35);
    box-shadow: 0 24px 65px rgba(0, 0, 0, .30), 0 0 40px rgba(74, 222, 128, .08);
}

.result-card.poisonous {
    border-color: rgba(251, 113, 133, .38);
    box-shadow: 0 24px 65px rgba(0, 0, 0, .30), 0 0 40px rgba(251, 113, 133, .08);
}

.result-label {
    color: var(--muted);
    font-size: .76rem;
    font-weight: 850;
    letter-spacing: .13em;
    text-transform: uppercase;
}

.result-name {
    margin-top: .55rem;
    font-size: clamp(2.5rem, 6vw, 4rem);
    line-height: 1;
    font-weight: 950;
}

.result-name.edible { color: #86efac; }
.result-name.poisonous { color: #fda4af; }

.result-copy {
    margin-top: .9rem;
    color: #b7d7c1;
    font-size: .92rem;
    line-height: 1.55;
}

.confidence-track {
    height: 12px;
    width: 100%;
    margin-top: 1.3rem;
    background: rgba(255, 255, 255, .08);
    border-radius: 999px;
    overflow: hidden;
}

.confidence-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #4ade80, #a3e635);
}

.probability-card, .layer-card {
    padding: 1rem;
    border-radius: 17px;
    background: rgba(14, 35, 24, .82);
    border: 1px solid var(--border);
    text-align: center;
}

.probability-value {
    color: var(--text);
    font-size: 1.35rem;
    font-weight: 850;
}

.probability-label {
    margin-top: .35rem;
    color: var(--muted);
    font-size: .7rem;
    font-weight: 800;
    letter-spacing: .08em;
    text-transform: uppercase;
}

.layer-card { min-height: 145px; }

.layer-index {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    margin: 0 auto .65rem;
    display: grid;
    place-items: center;
    background: linear-gradient(135deg, #22c55e, #84cc16);
    color: white;
    font-size: .78rem;
    font-weight: 900;
}

.layer-title {
    color: var(--text);
    font-size: .98rem;
    font-weight: 850;
}

.layer-detail {
    margin-top: .4rem;
    color: var(--muted);
    font-size: .81rem;
    line-height: 1.45;
}

div[data-baseweb="select"] > div {
    background-color: #10291c !important;
    border: 1px solid rgba(74, 222, 128, .20) !important;
    border-radius: 11px !important;
    color: #f0fdf4 !important;
}

div[data-testid="stSelectbox"] span {
    color: #f0fdf4 !important;
}

div[data-testid="stFormSubmitButton"] button {
    min-height: 52px;
    border: none;
    border-radius: 13px;
    background: linear-gradient(90deg, #15803d, #22c55e, #84cc16);
    color: white;
    font-weight: 850;
    box-shadow: 0 13px 30px rgba(34, 197, 94, .20);
}

div[data-testid="stMetric"], div[data-testid="stExpander"] {
    padding: 1rem;
    border-radius: 16px;
    background: rgba(14, 35, 24, .76);
    border: 1px solid var(--border);
}

hr { border-color: var(--border); }

@media (max-width: 768px) {
    .hero { padding: 1.7rem 1.3rem; border-radius: 21px; }
    .block-container { padding-left: 1rem; padding-right: 1rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_assets():
    missing = [
        path.name
        for path in (MODEL_PATH, SCALER_PATH, LABEL_ENCODER_PATH, METADATA_PATH)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError("Missing deployment files: " + ", ".join(missing))

    from tensorflow.keras.models import load_model

    model = load_model(MODEL_PATH, compile=False)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, scaler, label_encoder, metadata


try:
    model, scaler, label_encoder, metadata = load_assets()
except Exception as error:
    st.error(f"Could not load deployment assets: {error}")
    st.info("Run the Colab export cell and place all generated files beside app.py.")
    st.stop()


FEATURE_NAMES = metadata["feature_names"]
RAW_COLUMNS = metadata["raw_feature_columns"]
CATEGORY_VALUES = metadata["category_values"]
DISPLAY_NAMES = metadata["display_names"]
VALUE_LABELS = metadata["value_labels"]


def build_encoded_input(raw_values: dict) -> pd.DataFrame:
    """Reproduce pd.get_dummies(..., drop_first=True) for one prediction row."""
    row = {feature: 0.0 for feature in FEATURE_NAMES}

    for column, value in raw_values.items():
        dummy_name = f"{column}_{value}"
        if dummy_name in row:
            row[dummy_name] = 1.0
        # When dummy_name is absent, the selected value is the dropped baseline.

    return pd.DataFrame([row], columns=FEATURE_NAMES)


def readable_value(column: str, code: str) -> str:
    return VALUE_LABELS.get(column, {}).get(code, code)


if "prediction" not in st.session_state:
    st.session_state.prediction = None


with st.sidebar:
    st.title("🍄 Neural Mushroom")
    st.caption("Binary classification using TensorFlow and Keras")
    st.divider()

    accuracy = metadata.get("test_accuracy")
    if accuracy is not None:
        st.metric("Notebook test accuracy", f"{accuracy * 100:.2f}%")
    st.metric("Input features", len(FEATURE_NAMES))
    st.metric("Training epochs", metadata.get("epochs", 100))

    st.divider()
    st.markdown("### Network configuration")
    st.caption(
        f"**Optimizer:** {metadata.get('optimizer', 'adam')}  \n"
        f"**Loss:** {metadata.get('loss', 'binary_crossentropy')}  \n"
        f"**Batch size:** {metadata.get('batch_size', 4)}  \n"
        f"**Threshold:** {metadata.get('threshold', 0.5)}"
    )
    st.warning(
        "Educational classifier only. Never use this application to decide "
        "whether a real mushroom is safe to eat."
    )


st.markdown(
    """
<div class="hero">
<div class="hero-badge">🍄 Deep Learning Classification</div>
<h1>Neural Mushroom Safety Classifier</h1>
<p>Enter observed mushroom characteristics and let the trained Keras Sequential network estimate whether the pattern resembles an edible or poisonous sample in the training dataset.</p>
</div>
""",
    unsafe_allow_html=True,
)


input_col, result_col = st.columns([1.38, .82], gap="large")

with input_col:
    st.markdown(
        """
<div class="section-kicker">Neural network inputs</div>
<div class="section-title">Describe the mushroom</div>
<div class="section-copy">Choose the categorical characteristics used during model training.</div>
""",
        unsafe_allow_html=True,
    )

    with st.form("mushroom_prediction_form"):
        selected = {}

        tabs = st.tabs(
            ["🍄 Cap & odor", "🧬 Gills & stalk", "⭕ Ring & veil", "🌿 Environment"]
        )

        groups = [
            [
                "cap-shape", "cap-surface", "cap-color", "bruises", "odor"
            ],
            [
                "gill-attachment", "gill-spacing", "gill-size", "gill-color",
                "stalk-shape", "stalk-root", "stalk-surface-above-ring",
                "stalk-surface-below-ring", "stalk-color-above-ring",
                "stalk-color-below-ring"
            ],
            [
                "veil-color", "ring-number", "ring-type", "spore-print-color"
            ],
            [
                "population", "habitat"
            ],
        ]

        for tab, columns in zip(tabs, groups):
            with tab:
                left, right = st.columns(2)
                for index, column in enumerate(columns):
                    target = left if index % 2 == 0 else right
                    options = CATEGORY_VALUES[column]
                    with target:
                        selected[column] = st.selectbox(
                            DISPLAY_NAMES.get(column, column.replace("-", " ").title()),
                            options,
                            format_func=lambda value, col=column: readable_value(col, value),
                            key=f"input_{column}",
                        )

        st.write("")
        submitted = st.form_submit_button(
            "Run neural classification",
            type="primary",
            use_container_width=True,
        )


if submitted:
    try:
        encoded = build_encoded_input(selected)
        scaled = scaler.transform(encoded)

        poisonous_probability = float(
            model.predict(scaled, verbose=0).reshape(-1)[0]
        )
        poisonous_probability = float(np.clip(poisonous_probability, 0.0, 1.0))
        edible_probability = 1.0 - poisonous_probability

        threshold = float(metadata.get("threshold", 0.5))
        encoded_class = 1 if poisonous_probability >= threshold else 0
        class_code = str(label_encoder.inverse_transform([encoded_class])[0])

        class_labels = metadata.get(
            "class_labels",
            {"e": "Edible", "p": "Poisonous"},
        )
        prediction_label = class_labels.get(class_code, class_code)

        st.session_state.prediction = {
            "label": prediction_label,
            "class_code": class_code,
            "edible_probability": edible_probability,
            "poisonous_probability": poisonous_probability,
            "confidence": max(edible_probability, poisonous_probability),
        }
    except Exception as error:
        st.error(f"Neural-network prediction failed: {error}")


with result_col:
    st.markdown(
        """
<div class="section-kicker">Deep learning output</div>
<div class="section-title">Classification result</div>
<div class="section-copy">Generated by the trained sigmoid output neuron.</div>
""",
        unsafe_allow_html=True,
    )

    result = st.session_state.prediction

    if result is None:
        st.markdown(
            """
<div class="result-card">
<div class="result-label">Waiting for mushroom input</div>
<div class="result-name edible">—</div>
<div class="result-copy">Complete the characteristics and run the neural classification.</div>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        is_poisonous = result["class_code"] == "p"
        css_class = "poisonous" if is_poisonous else "edible"
        icon = "☠️" if is_poisonous else "✅"
        confidence_percent = result["confidence"] * 100

        st.markdown(
            f"""
<div class="result-card {css_class}">
<div class="result-label">Predicted class</div>
<div class="result-name {css_class}">{icon} {result['label']}</div>
<div class="result-copy">Model confidence for the predicted class: {confidence_percent:.2f}%</div>
<div class="confidence-track"><div class="confidence-fill" style="width:{confidence_percent:.2f}%"></div></div>
</div>
""",
            unsafe_allow_html=True,
        )

        st.write("")
        p1, p2 = st.columns(2)
        with p1:
            st.markdown(
                f"""
<div class="probability-card">
<div class="probability-value">{result['edible_probability'] * 100:.2f}%</div>
<div class="probability-label">Edible probability</div>
</div>
""",
                unsafe_allow_html=True,
            )
        with p2:
            st.markdown(
                f"""
<div class="probability-card">
<div class="probability-value">{result['poisonous_probability'] * 100:.2f}%</div>
<div class="probability-label">Poisonous probability</div>
</div>
""",
                unsafe_allow_html=True,
            )

        st.error(
            "Do not consume a mushroom based on this prediction. Identification "
            "of wild mushrooms requires a qualified local expert."
        )


st.write("")
st.divider()

st.markdown(
    """
<div class="section-kicker">Sequential architecture</div>
<div class="section-title">Inside the neural network</div>
<div class="section-copy">Dense hidden layers learn combinations of one-hot encoded mushroom characteristics.</div>
""",
    unsafe_allow_html=True,
)

architecture = metadata.get("architecture", [])
architecture_cols = st.columns(len(architecture) if architecture else 4)

for index, (column, layer) in enumerate(zip(architecture_cols, architecture), start=1):
    with column:
        units = layer["units"]
        output_text = (
            "Poisonous probability"
            if index == len(architecture)
            else "Hidden representation"
        )
        st.markdown(
            f"""
<div class="layer-card">
<div class="layer-index">{index}</div>
<div class="layer-title">{layer['layer']} · {units} neuron{'s' if units != 1 else ''}</div>
<div class="layer-detail">Activation: {layer['activation']}<br>{output_text}</div>
</div>
""",
            unsafe_allow_html=True,
        )

st.write("")
m1, m2, m3, m4 = st.columns(4)
accuracy = metadata.get("test_accuracy")
m1.metric("Test accuracy", f"{accuracy * 100:.2f}%" if accuracy is not None else "Not exported")
m2.metric("Epochs", metadata.get("epochs", 100))
m3.metric("Batch size", metadata.get("batch_size", 4))
m4.metric("Encoded inputs", len(FEATURE_NAMES))

with st.expander("View preprocessing and training details"):
    st.markdown(
        f"""
**Project type:** {metadata.get('project_type', 'Deep Learning Binary Classification')}  
**Framework:** {metadata.get('framework', 'TensorFlow / Keras')}  
**Optimizer:** {metadata.get('optimizer', 'adam')}  
**Loss function:** {metadata.get('loss', 'binary_crossentropy')}  
**Decision threshold:** {metadata.get('threshold', 0.5)}  

### Notebook workflow

1. Load the mushroom dataset.
2. Remove the `veil-type` column.
3. Separate `class` as the target.
4. One-hot encode categorical features using `drop_first=True`.
5. Encode the target classes with `LabelEncoder`.
6. Split the data with an 80/20 stratified train-test split.
7. Fit `StandardScaler` on the training features.
8. Train Dense layers `64 → 32 → 16 → 1`.
9. Use ReLU in hidden layers and sigmoid for binary classification.
"""
    )

st.caption("Deep Learning Mushroom Classifier · TensorFlow, Keras and Streamlit")
