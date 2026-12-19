"""Train and evaluate the static fingerspelling classifier.

Usage: python training_pipeline.py --boris ../asl-datasets/boris.zip --jai ../asl-datasets/jai.zip --utsav ../asl-datasets/utsav.zip
The datasets are downloaded separately; see README for provenance.
"""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import joblib

LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY"  # J and Z require motion.


def features(raw):
    points = np.asarray(raw, dtype=np.float32).reshape(-1, 21, 3)
    points = points - points[:, :1, :]
    scale = np.max(np.linalg.norm(points, axis=2), axis=1)
    return (points / np.maximum(scale[:, None, None], 1e-6)).reshape(-1, 63)


def load_boris(path):
    xs, ys = [], []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            parts = name.split("/")
            if len(parts) == 3 and parts[0] == "landmarks" and parts[1] in LETTERS and name.endswith(".npy"):
                xs.append(np.load(io.BytesIO(archive.read(name))).reshape(63))
                ys.append(parts[1])
    return features(np.asarray(xs)), np.asarray(ys)


def load_jai(path):
    with zipfile.ZipFile(path) as archive:
        frame = pd.read_csv(io.BytesIO(archive.read("asl_landmarks_final.csv")))
    frame = frame[frame.label.isin(list(LETTERS))]
    return features(frame.drop(columns="label").to_numpy()), frame.label.to_numpy()


def load_utsav(path):
    with zipfile.ZipFile(path) as archive:
        frame = pd.read_csv(io.BytesIO(archive.read("ASL_Dataset_Utsav/Gesture_data.csv")))
    frame = frame[frame.label.isin(list(LETTERS))]
    return features(frame.drop(columns="label").to_numpy()), frame.label.to_numpy()


def mirror(data):
    points = data.reshape(-1, 21, 3).copy()
    points[:, :, 0] *= -1
    return points.reshape(-1, 63)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--boris", required=True, type=Path)
    parser.add_argument("--jai", required=True, type=Path)
    parser.add_argument("--utsav", required=True, type=Path)
    args = parser.parse_args()

    xb, yb = load_boris(args.boris)
    xj, yj = load_jai(args.jai)
    xu, yu = load_utsav(args.utsav)
    xbtrain, xbtest, ybtrain, ybtest = train_test_split(xb, yb, test_size=0.2, stratify=yb, random_state=42)
    xjtrain, xjtest, yjtrain, yjtest = train_test_split(xj, yj, test_size=0.2, stratify=yj, random_state=42)
    xutrain, xutest, yutrain, yutest = train_test_split(xu, yu, test_size=0.2, stratify=yu, random_state=42)
    # N has few examples in the Jaisurya source and is easily confused with M/A.
    # Repeat only training examples; never copy held-out rows into training.
    n_examples = xjtrain[yjtrain == "N"]
    xtrain = np.concatenate([xbtrain, xjtrain, xutrain, np.tile(n_examples, (16, 1))])
    ytrain = np.concatenate([ybtrain, yjtrain, yutrain, np.repeat("N", len(n_examples) * 16)])
    xtrain = np.concatenate([xtrain, mirror(xtrain)])
    ytrain = np.concatenate([ytrain, ytrain])
    model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(96, 64), max_iter=350, early_stopping=True, n_iter_no_change=18, random_state=42))
    encode = {letter: i for i, letter in enumerate(LETTERS)}
    model.fit(xtrain, np.array([encode[x] for x in ytrain]))
    holdout = np.array([LETTERS[i] for i in model.predict(xbtest)])
    cross = np.array([LETTERS[i] for i in model.predict(xjtest)])
    utest = np.array([LETTERS[i] for i in model.predict(xutest)])
    print("Boris held-out accuracy:", accuracy_score(ybtest, holdout))
    print("Jai held-out accuracy:", accuracy_score(yjtest, cross))
    print("Utsav held-out accuracy:", accuracy_score(yutest, utest))
    print("Jai report:\n", classification_report(yjtest, cross, zero_division=0))
    print("Utsav report:\n", classification_report(yutest, utest, zero_division=0))

    out = Path(__file__).parent / "public" / "models"
    out.mkdir(parents=True, exist_ok=True)
    scaler, mlp = model.steps[0][1], model.steps[1][1]
    artifact = {
        "classes": list(LETTERS),
        "mean": scaler.mean_.round(7).tolist(),
        "scale": scaler.scale_.round(7).tolist(),
        "weights": [w.round(6).tolist() for w in mlp.coefs_],
        "biases": [b.round(6).tolist() for b in mlp.intercepts_],
        "note": "Static handshape classifier trained on three sources with horizontal mirror augmentation and targeted N training repeats; J and Z require motion."
    }
    (out / "classifier.json").write_text(json.dumps(artifact, separators=(",", ":")), encoding="utf-8")
    model_dir = Path(__file__).parent / "models"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(model, model_dir / "asl_static_letters.joblib")
    metrics = {
        "boris_holdout_accuracy": round(accuracy_score(ybtest, holdout), 4),
        "jai_holdout_accuracy": round(accuracy_score(yjtest, cross), 4),
        "boris_train_samples": len(xbtrain),
        "boris_test_samples": len(xbtest),
        "jai_train_samples": len(xjtrain),
        "jai_test_samples": len(xjtest),
        "utsav_train_samples": len(xutrain),
        "utsav_test_samples": len(xutest),
        "utsav_holdout_accuracy": round(accuracy_score(yutest, utest), 4),
        "training_augmentation": "Horizontal mirroring of training examples; Jaisurya N training rows repeated 16 times before mirroring.",
        "target_letter_recall": {letter: {
            "jai": round(float(np.mean(cross[yjtest == letter] == letter)), 3),
            "utsav": round(float(np.mean(utest[yutest == letter] == letter)), 3),
        } for letter in "RGNU"},
        "evaluation_note": "Frame-level splits can contain adjacent frames from the same signer; scores do not measure unseen-signer performance.",
        "classes": LETTERS,
    }
    (Path(__file__).parent / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
