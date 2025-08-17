# ml/evaluate.py
"""
Evaluate the trained financial health classification model on the held-out test set.

This script:
1. Loads the preprocessed dataset.
2. Splits it into train/val/test (using the same logic as during training).
3. Loads the saved trained model.
4. Runs predictions on the test set.
5. Generates evaluation metrics:
   - Confusion Matrix
   - Classification Report (Precision, Recall, F1-Score, Accuracy)
"""

import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from config import DATA_PATH, CLASSES, MODEL_PATH
from ml.preprocess import load_and_prepare, split_train_val_test
from ml.train import df_to_tf_dataset


def main():
    # -------------------------------------------------------
    # 1. Load & preprocess the full dataset
    # -------------------------------------------------------
    df = load_and_prepare(DATA_PATH)

    # -------------------------------------------------------
    # 2. Split dataset into train, validation, and test
    #    - We only need the test set here for evaluation
    # -------------------------------------------------------
    _, _, test_df = split_train_val_test(df)

    # Convert test dataframe into a TensorFlow dataset (no shuffle, since we want reproducibility)
    test_ds = df_to_tf_dataset(test_df, shuffle=False)

    # -------------------------------------------------------
    # 3. Load the trained model
    # -------------------------------------------------------
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Loaded trained model from: {MODEL_PATH}\n")

    # -------------------------------------------------------
    # 4. Run predictions on test dataset
    # -------------------------------------------------------
    y_true = []  # ground-truth labels
    y_pred = []  # predicted labels

    for features, labels in test_ds:
        # Get probability distribution for each class
        probs = model.predict(features, verbose=0)

        # Choose the class with highest probability
        preds = np.argmax(probs, axis=1)

        # Store predictions and true labels
        y_pred.extend(preds)
        y_true.extend(labels.numpy())

    # -------------------------------------------------------
    # 5. Generate metrics
    # -------------------------------------------------------

    # Confusion matrix shows how predictions are distributed across classes
    cm = confusion_matrix(y_true, y_pred)

    # Classification report gives precision, recall, f1-score per class
    cr = classification_report(y_true, y_pred, target_names=CLASSES)

    print("Confusion Matrix:")
    print(cm, "\n")

    print("Classification Report:")
    print(cr)


if __name__ == "__main__":
    main()