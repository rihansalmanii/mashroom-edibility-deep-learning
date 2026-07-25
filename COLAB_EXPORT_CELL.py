# Run this cell AFTER model training and evaluation in the same Colab notebook.

from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.metrics import accuracy_score

EXPORT_DIR = Path("/content/mushroom_dl_deployment")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

# Recalculate test accuracy from the trained model.
y_pred_prob = model.predict(X_test, verbose=0).reshape(-1)
y_pred = (y_pred_prob >= 0.5).astype(int)
test_accuracy = float(accuracy_score(y_test, y_pred))

# Save model and fitted preprocessing objects.
model.save(EXPORT_DIR / "mushroom_dl_model.keras")
joblib.dump(scaler, EXPORT_DIR / "mushroom_scaler.joblib")
joblib.dump(le, EXPORT_DIR / "mushroom_label_encoder.joblib")

# Raw feature columns before get_dummies.
raw_feature_columns = [
    "cap-shape",
    "cap-surface",
    "cap-color",
    "bruises",
    "odor",
    "gill-attachment",
    "gill-spacing",
    "gill-size",
    "gill-color",
    "stalk-shape",
    "stalk-root",
    "stalk-surface-above-ring",
    "stalk-surface-below-ring",
    "stalk-color-above-ring",
    "stalk-color-below-ring",
    "veil-color",
    "ring-number",
    "ring-type",
    "spore-print-color",
    "population",
    "habitat",
]

# Capture exact category values from the cleaned dataframe.
category_values = {
    column: sorted(df[column].astype(str).unique().tolist())
    for column in raw_feature_columns
}

display_names = {
    column: column.replace("-", " ").title()
    for column in raw_feature_columns
}

value_labels = {
    "cap-shape": {
        "b": "Bell", "c": "Conical", "f": "Flat",
        "k": "Knobbed", "s": "Sunken", "x": "Convex"
    },
    "cap-surface": {
        "f": "Fibrous", "g": "Grooves", "s": "Smooth", "y": "Scaly"
    },
    "cap-color": {
        "b": "Buff", "c": "Cinnamon", "e": "Red", "g": "Gray",
        "n": "Brown", "p": "Pink", "r": "Green", "u": "Purple",
        "w": "White", "y": "Yellow"
    },
    "bruises": {"f": "No", "t": "Yes"},
    "odor": {
        "a": "Almond", "c": "Creosote", "f": "Foul", "l": "Anise",
        "m": "Musty", "n": "None", "p": "Pungent",
        "s": "Spicy", "y": "Fishy"
    },
    "gill-attachment": {"a": "Attached", "f": "Free"},
    "gill-spacing": {"c": "Close", "w": "Crowded"},
    "gill-size": {"b": "Broad", "n": "Narrow"},
    "gill-color": {
        "b": "Buff", "e": "Red", "g": "Gray", "h": "Chocolate",
        "k": "Black", "n": "Brown", "o": "Orange", "p": "Pink",
        "r": "Green", "u": "Purple", "w": "White", "y": "Yellow"
    },
    "stalk-shape": {"e": "Enlarging", "t": "Tapering"},
    "stalk-root": {
        "?": "Missing", "b": "Bulbous", "c": "Club",
        "e": "Equal", "r": "Rooted"
    },
    "stalk-surface-above-ring": {
        "f": "Fibrous", "k": "Silky", "s": "Smooth", "y": "Scaly"
    },
    "stalk-surface-below-ring": {
        "f": "Fibrous", "k": "Silky", "s": "Smooth", "y": "Scaly"
    },
    "stalk-color-above-ring": {
        "b": "Buff", "c": "Cinnamon", "e": "Red", "g": "Gray",
        "n": "Brown", "o": "Orange", "p": "Pink",
        "w": "White", "y": "Yellow"
    },
    "stalk-color-below-ring": {
        "b": "Buff", "c": "Cinnamon", "e": "Red", "g": "Gray",
        "n": "Brown", "o": "Orange", "p": "Pink",
        "w": "White", "y": "Yellow"
    },
    "veil-color": {"n": "Brown", "o": "Orange", "w": "White", "y": "Yellow"},
    "ring-number": {"n": "None", "o": "One", "t": "Two"},
    "ring-type": {
        "e": "Evanescent", "f": "Flaring", "l": "Large",
        "n": "None", "p": "Pendant"
    },
    "spore-print-color": {
        "b": "Buff", "h": "Chocolate", "k": "Black", "n": "Brown",
        "o": "Orange", "r": "Green", "u": "Purple",
        "w": "White", "y": "Yellow"
    },
    "population": {
        "a": "Abundant", "c": "Clustered", "n": "Numerous",
        "s": "Scattered", "v": "Several", "y": "Solitary"
    },
    "habitat": {
        "d": "Woods", "g": "Grasses", "l": "Leaves",
        "m": "Meadows", "p": "Paths", "u": "Urban", "w": "Waste"
    },
}

metadata = {
    "project_type": "Deep Learning Binary Classification",
    "framework": "TensorFlow / Keras",
    "optimizer": "adam",
    "loss": "binary_crossentropy",
    "metric": "accuracy",
    "epochs": 100,
    "batch_size": 4,
    "threshold": 0.5,
    "test_accuracy": test_accuracy,
    "training_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "feature_names": list(X.columns),
    "raw_feature_columns": raw_feature_columns,
    "category_values": category_values,
    "display_names": display_names,
    "value_labels": value_labels,
    "classes": le.classes_.tolist(),
    "class_labels": {"e": "Edible", "p": "Poisonous"},
    "architecture": [
        {"layer": "Dense", "units": 64, "activation": "relu"},
        {"layer": "Dense", "units": 32, "activation": "relu"},
        {"layer": "Dense", "units": 16, "activation": "relu"},
        {"layer": "Dense", "units": 1, "activation": "sigmoid"},
    ],
}

with open(EXPORT_DIR / "model_metadata.json", "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=2)

print(f"Deployment files saved to: {EXPORT_DIR}")
for path in sorted(EXPORT_DIR.iterdir()):
    print(" -", path.name)

# Optional: create one ZIP for easier download from Colab.
import shutil
zip_path = shutil.make_archive(
    "/content/mushroom_dl_deployment",
    "zip",
    EXPORT_DIR,
)
print("ZIP created:", zip_path)
