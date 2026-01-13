import tensorflow as tf

def build_dl_model(input_dim):
    model = tf.keras.Sequential([
    # tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(128, activation='relu', input_shape=(input_dim,)),
    # tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),
    # tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(3, activation='sigmoid')
    ])


    model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
    )
    return model

import numpy as np
from sklearn.model_selection import StratifiedKFold

def cross_validate_dl(X, y, input_dim, folds=3):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scores = []

    for train_idx, val_idx in skf.split(X, y):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = build_dl_model(input_dim)
        model.fit(X_tr, y_tr, epochs=10, batch_size=32, verbose=0)

        loss, acc = model.evaluate(X_val, y_val, verbose=0)
        scores.append(acc)

    print("CV scores:", scores)
    print("Mean accuracy:", np.mean(scores))
