import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
MAX_TOKENS = 20000
MAX_LENGTH = 250
BATCH_SIZE = 64
EPOCHS = 8

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "aclImdb"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)


# ==========================================
# 2. LOAD IMDb DATASET
# ==========================================

def load_reviews(folder):

    reviews = []
    labels = []

    for sentiment, label in [("neg", 0), ("pos", 1)]:

        sentiment_folder = folder / sentiment

        files = sorted(sentiment_folder.glob("*.txt"))

        for file in files:

            review = file.read_text(
                encoding="utf-8",
                errors="ignore"
            )

            reviews.append(review)
            labels.append(label)

    return reviews, labels


print("\nLoading IMDb training dataset...")

X_train_all, y_train_all = load_reviews(
    DATA_DIR / "train"
)

print("Training reviews:", len(X_train_all))


print("\nLoading IMDb testing dataset...")

X_test, y_test = load_reviews(
    DATA_DIR / "test"
)

print("Testing reviews:", len(X_test))


# ==========================================
# 3. TRAIN / VALIDATION SPLIT
# ==========================================

X_train, X_val, y_train, y_val = train_test_split(
    X_train_all,
    y_train_all,
    test_size=0.15,
    random_state=SEED,
    stratify=y_train_all
)

y_train = np.array(y_train)
y_val = np.array(y_val)
y_test = np.array(y_test)

print("\nDataset split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# ==========================================
# 4. TEXT VECTORIZATION
# ==========================================

vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=MAX_TOKENS,
    output_mode="int",
    output_sequence_length=MAX_LENGTH
)

text_dataset = tf.data.Dataset.from_tensor_slices(
    X_train
).batch(BATCH_SIZE)

print("\nBuilding vocabulary...")

vectorizer.adapt(text_dataset)


# ==========================================
# 5. BUILD LSTM MODEL
# ==========================================

model = tf.keras.Sequential([

    tf.keras.Input(shape=(), dtype=tf.string),

    vectorizer,

    tf.keras.layers.Embedding(
        input_dim=MAX_TOKENS,
        output_dim=128,
        mask_zero=True
    ),

    tf.keras.layers.LSTM(
        64,
        dropout=0.3
    ),

    tf.keras.layers.Dense(
        32,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )

])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nLSTM Model Architecture:")
model.summary()


# ==========================================
# 6. TRAINING CALLBACKS
# ==========================================

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        patience=1,
        factor=0.5
    )

]



# ==========================================
# 7. TRAIN LSTM
# ==========================================

print("\nStarting LSTM training...")

# Convert review text into TensorFlow string tensors.
X_train_tensor = tf.constant(X_train, dtype=tf.string)
X_val_tensor = tf.constant(X_val, dtype=tf.string)

# Create TensorFlow datasets.
train_dataset = tf.data.Dataset.from_tensor_slices(
    (X_train_tensor, y_train)
)

train_dataset = (
    train_dataset
    .shuffle(10000, seed=SEED)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

validation_dataset = tf.data.Dataset.from_tensor_slices(
    (X_val_tensor, y_val)
)

validation_dataset = (
    validation_dataset
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# Train the model.
history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=2
)

# Save trained model weights.
model.save_weights(
    MODEL_DIR / "lstm_sentiment.weights.h5"
)

# Save vocabulary separately.
vocabulary = vectorizer.get_vocabulary()

pd.Series(vocabulary).to_csv(
    MODEL_DIR / "lstm_vocabulary.csv",
    index=False,
    header=False
)

print("\nBest LSTM weights and vocabulary saved!")


# ==========================================
# 8. TEST MODEL
# ==========================================

print("\nEvaluating on original IMDb test dataset...")

# Convert test reviews into TensorFlow string tensors.
X_test_tensor = tf.constant(X_test, dtype=tf.string)

test_dataset = tf.data.Dataset.from_tensor_slices(
    X_test_tensor
).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

probabilities = model.predict(
    test_dataset
).flatten()

predictions = (
    probabilities >= 0.5
).astype(int)


# ==========================================
# 9. EVALUATION METRICS
# ==========================================

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions
)

recall = recall_score(
    y_test, predictions
)

f1 = f1_score(
    y_test, predictions
)

print("\nLSTM TEST RESULTS")
print("-------------------------")
print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        target_names=["Negative", "Positive"]
    )
)


# ==========================================
# 10. SAVE EVALUATION RESULTS
# ==========================================

fpr, tpr, thresholds = roc_curve(
    y_test,
    probabilities
)

roc_auc = auc(fpr, tpr)

metrics = pd.DataFrame([{
    "model": "LSTM",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "auc": roc_auc
}])

metrics.to_csv(
    RESULT_DIR / "lstm_eval.csv",
    index=False
)

print("\nEvaluation metrics saved.")


# ==========================================
# 11. SAVE TRAINING HISTORY
# ==========================================

pd.DataFrame(
    history.history
).to_csv(
    RESULT_DIR / "lstm_training_history.csv",
    index=False
)


# ==========================================
# 12. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    predictions
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Positive"]
)

display.plot(cmap="Blues")

plt.title("LSTM Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "lstm_confusion_matrix.png"
)

plt.close()


# ==========================================
# 13. ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("LSTM Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "lstm_accuracy.png"
)

plt.close()


# ==========================================
# 14. LOSS GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("LSTM Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "lstm_loss.png"
)

plt.close()


# ==========================================
# 15. ROC CURVE
# ==========================================

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    label=f"LSTM AUC = {roc_auc:.4f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.title("LSTM ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "lstm_roc_curve.png"
)

plt.close()


# ==========================================
# 16. FINISHED
# ==========================================

print("\n================================")
print("LSTM TRAINING COMPLETED!")
print("================================")

print("\nSaved model:")
print(MODEL_DIR / "lstm_sentiment.keras")

print("\nSaved evaluation results:")
print(RESULT_DIR)

print("\nAll graphs and metrics have been saved.")