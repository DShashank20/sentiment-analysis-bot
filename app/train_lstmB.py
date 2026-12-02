"""Train an original LSTM sentiment classifier for the Streamlit app.

Expected CSV columns: review (or text) and sentiment (or label).
Labels may be Positive/Negative or 1/0.
"""
import argparse
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report


def find_column(columns, choices):
    lookup = {str(c).strip().lower(): c for c in columns}
    for name in choices:
        if name in lookup:
            return lookup[name]
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='Path to IMDb/review CSV')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--max-tokens', type=int, default=20000)
    parser.add_argument('--sequence-length', type=int, default=250)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    text_col = find_column(df.columns, ['review', 'text', 'reviews', 'content'])
    label_col = find_column(df.columns, ['sentiment', 'label', 'target', 'class'])
    if text_col is None or label_col is None:
        raise ValueError(f'Could not identify review and sentiment columns. Found: {list(df.columns)}')

    data = df[[text_col, label_col]].dropna().copy()
    data[text_col] = data[text_col].astype(str).str.strip()
    data = data[data[text_col].str.len() > 0]
    labels = data[label_col].astype(str).str.strip().str.lower()
    mapping = {'positive': 1, 'pos': 1, '1': 1, '1.0': 1,
               'negative': 0, 'neg': 0, '0': 0, '0.0': 0}
    y = labels.map(mapping)
    valid = y.notna()
    data = data.loc[valid]
    y = y.loc[valid].astype('int32').to_numpy()
    x = data[text_col].to_numpy(dtype=str)
    if len(x) < 100:
        raise ValueError(f'Only {len(x)} usable rows. Use a larger labelled dataset.')
    if len(np.unique(y)) != 2:
        raise ValueError('The dataset must contain both positive and negative labels.')

    # Stratified 70/15/15 train-validation-test split.
    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=0.30, random_state=42, stratify=y)
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=args.max_tokens,
        output_mode='int',
        output_sequence_length=args.sequence_length,
        standardize='lower_and_strip_punctuation')
    vectorizer.adapt(tf.data.Dataset.from_tensor_slices(x_train).batch(256))

    text_input = tf.keras.Input(shape=(), dtype=tf.string, name='review_text')
    tokens = vectorizer(text_input)
    embedding = tf.keras.layers.Embedding(args.max_tokens, 128, mask_zero=True, name='word_embedding')(tokens)
    sequence = tf.keras.layers.LSTM(64, dropout=0.30, recurrent_dropout=0.0, name='lstm')(embedding)
    hidden = tf.keras.layers.Dense(32, activation='relu', name='dense_features')(sequence)
    hidden = tf.keras.layers.Dropout(0.40, name='dropout')(hidden)
    output = tf.keras.layers.Dense(1, activation='sigmoid', name='sentiment_probability')(hidden)
    model = tf.keras.Model(text_input, output, name='IMDb_LSTM_Sentiment')
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss='binary_crossentropy', metrics=['accuracy', tf.keras.metrics.Precision(name='precision'),
                  tf.keras.metrics.Recall(name='recall')])
    model.summary()

    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint('models/lstm_sentiment.keras', monitor='val_loss', save_best_only=True)
    ]
    history = model.fit(x_train, y_train, validation_data=(x_val, y_val),
                        epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks, verbose=1)

    # Reload best checkpoint before test evaluation.
    model = tf.keras.models.load_model('models/lstm_sentiment.keras')
    probabilities = model.predict(x_test, batch_size=args.batch_size, verbose=0).reshape(-1)
    predictions = (probabilities >= 0.5).astype('int32')
    metrics = {
        'accuracy': accuracy_score(y_test, predictions),
        'precision': precision_score(y_test, predictions, zero_division=0),
        'recall': recall_score(y_test, predictions, zero_division=0),
        'f1': f1_score(y_test, predictions, zero_division=0),
        'auc': roc_auc_score(y_test, probabilities)
    }
    pd.DataFrame([{'metric': k, 'value': float(v)} for k, v in metrics.items()]).to_csv('results/lstm_eval.csv', index=False)
    pd.DataFrame(history.history).to_csv('results/lstm_training_history.csv', index=False)
    print('\nTest metrics:')
    for name, value in metrics.items():
        print(f'{name}: {value:.4f}')
    print('\nClassification report:')
    print(classification_report(y_test, predictions, target_names=['Negative', 'Positive'], zero_division=0))

    # Save training/validation curves for the project report.
    hist = pd.DataFrame(history.history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(hist['loss'], label='Training loss')
    axes[0].plot(hist['val_loss'], label='Validation loss')
    axes[0].set_title('LSTM Training and Validation Loss')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].legend()
    axes[1].plot(hist['accuracy'], label='Training accuracy')
    axes[1].plot(hist['val_accuracy'], label='Validation accuracy')
    axes[1].set_title('LSTM Training and Validation Accuracy')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy'); axes[1].legend()
    fig.tight_layout()
    fig.savefig('results/lstm_learning_curves.png', dpi=160)
    print('\nSaved model: models/lstm_sentiment.keras')
    print('Saved metrics: results/lstm_eval.csv')
    print('Saved learning curves: results/lstm_learning_curves.png')

if __name__ == '__main__':
    main()
