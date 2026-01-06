"""
Train the neural network model
512 batch size, 200 epochs
"""

import numpy as np
from sklearn.model_selection import train_test_split

def prepare_training_data(features, labels, test_size=0.2, random_seed=123):
    """
    Split data into train and test sets
    """
    print("\n--- Preparing Training Data ---")
    print(f"Total samples: {len(features)}")
    print(f"Test size: {test_size*100}%")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_seed,
        stratify=labels  # Keep class balance
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Testing set: {X_test.shape}")
    
    # Check class distribution
    train_ones = np.sum(y_train)
    test_ones = np.sum(y_test)
    
    print(f"Training - ASD: {train_ones}, Non-ASD: {len(y_train)-train_ones}")
    print(f"Testing - ASD: {test_ones}, Non-ASD: {len(y_test)-test_ones}")
    
    return X_train, X_test, y_train, y_test

def train_the_model(model, X_train, y_train, callbacks_list, 
                   batch_size=512, epochs=200, validation_split=0.2):
    """
    Train the neural network
    Returns training history
    """
    print("\n--- Starting Model Training ---")
    print(f"Batch size: {batch_size}")
    print(f"Epochs: {epochs}")
    print(f"Validation split: {validation_split*100}%")
    
    # Train model
    history = model.fit(
        X_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=validation_split,
        callbacks=callbacks_list,
        verbose=1
    )
    
    print("Training completed")
    
    return history