# Neural Mushroom Classifier

A Streamlit application for the mushroom binary-classification neural network trained in `mashroom.ipynb`.

## Model

- Dense 64 → Dense 32 → Dense 16 → Dense 1
- Hidden activation: ReLU
- Output activation: sigmoid
- Loss: binary cross-entropy
- Optimizer: Adam
- Feature processing: one-hot encoding with `drop_first=True`, followed by `StandardScaler`
- Target: `e` (edible) or `p` (poisonous)

## Required deployment files

Place these files in the same folder as `app.py`:

- `mushroom_dl_model.keras`
- `mushroom_scaler.joblib`
- `mushroom_label_encoder.joblib`
- `model_metadata.json`

Generate them by running `COLAB_EXPORT_CELL.py` as the final cell of the trained notebook.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Safety

This project is educational. Never use a machine-learning prediction to decide whether a wild mushroom is safe to eat.
