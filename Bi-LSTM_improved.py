"""
Bi-LSTM_improved.py - BiLSTM with GloVe embeddings + multi-head self-attention

Architecture differences from run_lstm_ver4.py / BiLSTM_ver6.ipynb:
  - Frozen GloVe embeddings (trainable=False) rather than unfrozen
  - MultiHeadAttention (8 heads) rather than a single-head Attention layer
  - Simpler head: Dense(64, relu) -> Dropout(0.5) -> Dense(1, sigmoid)
    rather than pooling straight into the output

Fixed relative to the original draft of this script (see chat history for
the full list of issues found):
  - Uses this project's own cleaned/deduplicated IMDB_Binary_Class.csv
    (same text_clean/label columns, same 80/20 stratified split,
    random_state=42) instead of Keras's built-in imdb.load_data() dataset
    -- keeps this comparable to every other model in the project.
  - The test set is no longer passed as `validation_data` during training
    (that let the "test" set influence early stopping, which isn't a clean
    holdout). Validation is now carved out of the *training* split only
    (`validation_split=0.2`, matching run_lstm_ver4.py), and the test set
    is touched only once, after training, for final evaluation.
  - EarlyStopping now monitors `val_loss` (not training `accuracy`), with
    `restore_best_weights=True`, matching the project's other LSTM script.
  - The trained model and fitted tokenizer are now saved
    (`BiLSTM_improved_model.keras`, `tokenizer_improved.pkl`), so a later
    GradientSHAP step doesn't require retraining (see BiLSTM_improved.ipynb's
    "Fast-Track" reload + GradientSHAP cells).

Must be run on Colab (or another environment with a working TensorFlow +
GPU); see scripts/README.md for why this doesn't run in this project's
local cind860/tf311 environments by itself (this script assumes Drive is
already mounted by the calling notebook).
"""

import pickle

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    Bidirectional, Dense, Dropout, Embedding, GlobalAveragePooling1D,
    Input, LSTM, MultiHeadAttention,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

DATA_DIR = "/content/drive/MyDrive/CIND860"
GLOVE_PATH = f"{DATA_DIR}/glove.6B.100d.txt"
MAX_WORDS = 10000
MAX_LEN = 450
EMBED_DIM = 100
BATCH_SIZE = 64
EPOCHS = 20
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. Load data: same source/split as the rest of this project (not Keras's
# built-in imdb.load_data(), which is a different dataset/preprocessing).
# ---------------------------------------------------------------------------
print("Loading data...")
data = pd.read_csv(f"{DATA_DIR}/IMDB_Binary_Class.csv")
X_text = data["text_clean"]
y = data["label"]

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print("X_train:", X_train_text.shape, " X_test:", X_test_text.shape)

# ---------------------------------------------------------------------------
# 2. Tokenize
# ---------------------------------------------------------------------------
tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train_text)

X_train_seq = tokenizer.texts_to_sequences(X_train_text)
X_test_seq = tokenizer.texts_to_sequences(X_test_text)

X_train_pad = pad_sequences(X_train_seq, maxlen=MAX_LEN, padding="post", truncating="post")
X_test_pad = pad_sequences(X_test_seq, maxlen=MAX_LEN, padding="post", truncating="post")
print("X_train_pad:", X_train_pad.shape, " X_test_pad:", X_test_pad.shape)

# ---------------------------------------------------------------------------
# 3. Load GloVe embeddings
# ---------------------------------------------------------------------------
def load_glove(glove_file, vocab_size=MAX_WORDS, embed_dim=EMBED_DIM):
    embeddings_index = {}
    with open(glove_file, "r", encoding="utf-8") as f:
        for line in f:
            values = line.split()
            word = values[0]
            coefs = np.asarray(values[1:], dtype="float32")
            embeddings_index[word] = coefs

    embedding_matrix = np.zeros((vocab_size, embed_dim))
    word_index = tokenizer.word_index
    for word, i in word_index.items():
        if i < vocab_size:
            embedding_vector = embeddings_index.get(word)
            if embedding_vector is not None:
                embedding_matrix[i] = embedding_vector

    return embedding_matrix


print("\nLoading GloVe embeddings...")
embedding_matrix = load_glove(GLOVE_PATH)

# ---------------------------------------------------------------------------
# 4. Model: frozen GloVe embeddings + BiLSTM + multi-head self-attention
# ---------------------------------------------------------------------------
inputs = Input(shape=(MAX_LEN,), name="input")

x = Embedding(
    MAX_WORDS, EMBED_DIM,
    weights=[embedding_matrix],
    trainable=False,
    name="embedding",
)(inputs)

lstm_out = Bidirectional(LSTM(128, return_sequences=True, dropout=0.2), name="bilstm")(x)

# Multi-head self-attention
attention_out = MultiHeadAttention(num_heads=8, key_dim=16, name="attention")(
    query=lstm_out, value=lstm_out
)

global_pooling = GlobalAveragePooling1D(name="global_avg_pool")(attention_out)

x_dense = Dense(64, activation="relu", name="dense_1")(global_pooling)
x_dense = Dropout(0.5, name="dropout_1")(x_dense)
outputs = Dense(1, activation="sigmoid", name="output")(x_dense)

model = Model(inputs=inputs, outputs=outputs)

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
model.summary()

# ---------------------------------------------------------------------------
# 5. Train -- validation carved out of the *training* split only; the test
# set (X_test_pad/y_test) is held out untouched until the evaluation step
# below, not used as `validation_data` during training.
# ---------------------------------------------------------------------------
print("\nTraining...")
early_stopping = EarlyStopping(
    monitor="val_loss", patience=3, restore_best_weights=True
)

history = model.fit(
    X_train_pad, y_train,
    validation_split=0.2,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stopping],
    verbose=2,
)
print(f"Training complete! ({len(history.history['loss'])} epochs run)")

# Best validation checkpoint (the epoch restore_best_weights rolled back to)
val_loss = history.history["val_loss"]
val_accuracy = history.history["val_accuracy"]
best_epoch = int(np.argmin(val_loss)) + 1
best_val_loss = val_loss[best_epoch - 1]
best_val_accuracy = val_accuracy[best_epoch - 1]
print(f"\nBest Epoch: {best_epoch}")
print(f"Best Validation Loss: {best_val_loss:.4f}")
print(f"Best Validation Accuracy: {best_val_accuracy:.4f}")

# ---------------------------------------------------------------------------
# 6. Evaluate on the held-out test set (untouched during training)
# ---------------------------------------------------------------------------
print("\nEvaluating on held-out test set...")
final_loss, final_accuracy = model.evaluate(X_test_pad, y_test, verbose=0)
print(f"Test Loss: {final_loss:.4f}")
print(f"Test Accuracy: {final_accuracy:.4f}")

y_pred_proba = model.predict(X_test_pad, batch_size=BATCH_SIZE).ravel()
y_pred = (y_pred_proba >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)
print(f"  accuracy: {acc:.4f}")
print(f"  f1:       {f1:.4f}")
print(f"  roc_auc:  {auc:.4f}")

# ---------------------------------------------------------------------------
# 7. Save results, model, and tokenizer to Google Drive
# ---------------------------------------------------------------------------
print("\nSaving results...")

results_df = pd.DataFrame({
    "actual": y_test.values,
    "predicted": y_pred,
    "probability": y_pred_proba,
})
results_df.to_csv(f"{DATA_DIR}/test_results_bilstm_improved.csv", index=False)
print(f"\u2713 Test results saved to: {DATA_DIR}/test_results_bilstm_improved.csv")

metrics_df = pd.DataFrame({
    "metric": ["accuracy", "f1_score", "roc_auc"],
    "value": [acc, f1, auc],
})
metrics_df.to_csv(f"{DATA_DIR}/test_metrics_bilstm_improved.csv", index=False)
print(f"\u2713 Test metrics saved to: {DATA_DIR}/test_metrics_bilstm_improved.csv")

best_validation_df = pd.DataFrame({
    "Metric": ["Best Epoch", "Best Validation Loss", "Best Validation Accuracy"],
    "Value": [float(best_epoch), float(best_val_loss), float(best_val_accuracy)],
})
best_validation_df.to_csv(f"{DATA_DIR}/best_validation_bilstm_improved.csv", index=False)
print(f"\u2713 Best validation metrics saved to: {DATA_DIR}/best_validation_bilstm_improved.csv")

final_evaluation_df = pd.DataFrame({
    "Metric": ["Test Loss", "Test Accuracy"],
    "Value": [final_loss, final_accuracy],
})
final_evaluation_df.to_csv(f"{DATA_DIR}/final_test_evaluation_bilstm_improved.csv", index=False)
print(f"\u2713 Final test evaluation saved to: {DATA_DIR}/final_test_evaluation_bilstm_improved.csv")

# Save to local Colab disk first, then copy to Drive. Writing model.save()'s
# zip archive directly over the Drive FUSE mount can produce a truncated /
# invalid .keras file (a known Colab+Drive issue -- the file can appear with
# a plausible size but not actually be a valid zip); a plain binary copy
# afterward is far more reliable than streaming the save itself over Drive.
import shutil

LOCAL_DIR = "/content"

model.save(f"{LOCAL_DIR}/BiLSTM_improved_model.keras")
shutil.copy(f"{LOCAL_DIR}/BiLSTM_improved_model.keras", f"{DATA_DIR}/BiLSTM_improved_model.keras")
print(f"\u2713 Model saved to: {DATA_DIR}/BiLSTM_improved_model.keras")

with open(f"{LOCAL_DIR}/tokenizer_improved.pkl", "wb") as f:
    pickle.dump(tokenizer, f)
shutil.copy(f"{LOCAL_DIR}/tokenizer_improved.pkl", f"{DATA_DIR}/tokenizer_improved.pkl")
print(f"\u2713 Tokenizer saved to: {DATA_DIR}/tokenizer_improved.pkl")
