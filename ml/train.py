"""Responsibilities:
 - load & prepare the dataset 
 - convert pandas DataFrames to tf.data.Dataset
 - build preprocessing layers (Normalization, StringLookup, TextVectorization)
 - build, train and evaluate a Keras model
 - save the end-to-end SavedModel and metrics JSON
"""

import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

from config import (
    DATA_PATH, MODEL_PATH, METRICS_PATH, BATCH_SIZE, EPOCHS,
    PATIENCE, CLASSES
)
from ml.preprocess import (
    load_and_prepare, split_train_val_test,
    NUMERIC_COLS, CATEGORICAL_COLS, TEXT_COL
)


# ------------------------- convert DF -> tf.data.Dataset -------------------------

def df_to_tf_dataset(df, label_col="health_label", shuffle=True):
    """
    Convert a pandas DataFrame into a tf.data.Dataset of (feature_dict, label).
    - Numeric columns are shaped (n, 1) so Keras Input(shape=(1,)) lines up.
    - Categorical and text columns are string arrays (shape (n,))
    """
    df = df.copy()

    # Map string labels to integer ids using CLASSES ordering from config
    label_map = {c: i for i, c in enumerate(CLASSES)}
    labels = df[label_col].map(label_map).values.astype("int32")

    ds_dict = {}

    # Numeric features -> reshape to (n, 1) to match Input(shape=(1,))
    for c in NUMERIC_COLS:
        if c in df.columns:
            ds_dict[c] = df[c].astype("float32").values.reshape(-1, 1)
        else:
            # If a numeric column is missing, supply zeros
            ds_dict[c] = np.zeros((len(df), 1), dtype="float32")

    # Categorical features -> string arrays (shape (n,))
    for c in CATEGORICAL_COLS:
        if c in df.columns:
            ds_dict[c] = df[c].astype(str).values
        else:
            ds_dict[c] = np.array(["Unknown"] * len(df))

    # Text column -> string arrays (shape (n,))
    if TEXT_COL in df.columns:
        ds_dict[TEXT_COL] = df[TEXT_COL].astype(str).values
    else:
        ds_dict[TEXT_COL] = np.array([""] * len(df))

    # Build tf.data.Dataset
    ds = tf.data.Dataset.from_tensor_slices((ds_dict, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), reshuffle_each_iteration=True)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# ------------------------- Build preprocessing layers -------------------------

def build_preprocessing_layers(train_df):
    """
    Build and adapt preprocessing layers using the raw training DataFrame.
    train_df is a tf.data.Dataset of (features_dict, label)
    Returns:
      - numeric_normalizers: dict[col] -> layers.Normalization
      - cat_lookups: dict[col] -> layers.StringLookup (output_mode='one_hot')
      - text_encoder: a Keras Sequential that maps string -> fixed-size vector
    """
    # NUMERIC: Normalization layers (one per numeric feature)
    numeric_normalizers = {}
    for c in NUMERIC_COLS:
        norm = layers.Normalization(name=f"norm_{c}")
        # adapt expects shape (n, features). We have single feature -> reshape to (n,1)
        values = train_df[c].astype("float32").values.reshape(-1, 1)
        norm.adapt(values)
        numeric_normalizers[c] = norm

    # CATEGORICAL: StringLookup returning one-hot vectors
    cat_lookups = {}
    for c in CATEGORICAL_COLS:
        # StringLookup with output_mode='one_hot' yields a dense one-hot vector for each input
        lookup = layers.StringLookup(output_mode="one_hot", name=f"lookup_{c}")
        lookup.adapt(train_df[c].astype(str).values)
        cat_lookups[c] = lookup

    # TEXT: TextVectorization -> Embedding -> Pooling
    # - vectorizer maps raw strings to int token sequences
    # - Embedding maps tokens to vectors
    # - GlobalAveragePooling1D produces a fixed-size vector per input
    max_tokens = 5000
    seq_length = 16

    vectorizer = layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=seq_length,
        name="text_vectorizer"
    )
    vectorizer.adapt(train_df[TEXT_COL].astype(str).values)

    text_encoder = tf.keras.Sequential(
        [
            vectorizer,
            layers.Embedding(input_dim=max_tokens + 1, output_dim=16, mask_zero=True),
            layers.GlobalAveragePooling1D(),
        ],
        name="text_encoder"
    )

    return numeric_normalizers, cat_lookups, text_encoder


# ------------------------- Build the model -------------------------

def build_model(numeric_normalizers, cat_lookups, text_encoder):
    """
    Create a Keras model that accepts:
      - numeric inputs: Input(shape=(1,), dtype=float32)
      - categorical inputs: Input(shape=(), dtype=string)
      - text input: Input(shape=(), dtype=string)
    Preprocessing layers are applied inside the model so the saved model is an end-to-end artifact.
    """
    inputs = {}
    numeric_tensors = []
    cat_tensors = []

    # Numeric inputs + normalization
    for c in NUMERIC_COLS:
        inp = layers.Input(shape=(1,), dtype=tf.float32, name=c)
        inputs[c] = inp
        numeric_tensors.append(numeric_normalizers[c](inp))

    # Categorical inputs (strings) -> one-hot via StringLookup
    for c in CATEGORICAL_COLS:
        inp = layers.Input(shape=(), dtype=tf.string, name=c)  # scalar string per sample
        inputs[c] = inp
        cat_tensors.append(cat_lookups[c](inp))

    # Text input
    text_inp = layers.Input(shape=(), dtype=tf.string, name=TEXT_COL)
    inputs[TEXT_COL] = text_inp
    text_tensor = text_encoder(text_inp)

    # Concatenate all preprocessed parts
    all_features = layers.Concatenate(name="features_concat")(numeric_tensors + cat_tensors + [text_tensor])

    # Dense classifier head
    x = layers.Dense(128, activation="relu")(all_features)
    x = layers.Dropout(0.25)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax", name="pred")(x)

    model = Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ------------------------- Main training workflow -------------------------

def main():
    # 1) Load and prepare data using your preprocessing pipeline
    df = load_and_prepare(DATA_PATH)
    train_df, val_df, test_df = split_train_val_test(df)

    # 2) Convert DataFrames into tf.data.Dataset for training/inference
    train_ds = df_to_tf_dataset(train_df)
    val_ds = df_to_tf_dataset(val_df, shuffle=False)
    test_ds = df_to_tf_dataset(test_df, shuffle=False)

    # 3) Build preprocessing layers (adapt on raw train_df -- clearer & reliable)
    numeric_norms, cat_lookups, text_encoder = build_preprocessing_layers(train_df)

    # 4) Build the Keras model (preprocessing layers are wired inside)
    model = build_model(numeric_norms, cat_lookups, text_encoder)

    # 5) Train with EarlyStopping
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True
        )
    ]

    history = model.fit(
        train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=2
    )

    # 6) Evaluate on test set
    eval_metrics = model.evaluate(test_ds, verbose=0)
    metrics = dict(zip(model.metrics_names, [float(m) for m in eval_metrics]))

    # 7) Save model + metrics
    model.save(MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved model to: {MODEL_PATH}")
    print(f"Test metrics: {metrics}")


if __name__ == "__main__":
    main()