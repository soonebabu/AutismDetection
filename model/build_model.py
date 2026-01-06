

from tensorflow import keras
from tensorflow.keras import layers, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import callbacks

def create_neural_network(input_size, learning_rate=0.001):
    """
    Create the ANN model
    input_size: number of input features
    Returns model and callbacks
    """
    print("\n--- Building Neural Network ---")
    print(f"Input size: {input_size}")
    
    # Build model layer by layer
    model = Sequential()
    
    # Input layer
    model.add(layers.Input(shape=(input_size,)))
    
    # First hidden layer
    model.add(layers.Dense(128))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(0.3))
    
    # Second hidden layer
    model.add(layers.Dense(128))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(0.3))
    
    # Third hidden layer
    model.add(layers.Dense(64))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(0.3))
    
    # Output layer
    model.add(layers.Dense(1, activation='sigmoid'))
    
    # Setup callbacks
    # Reduce learning rate if not improving
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=0.000001,
        verbose=1
    )
    
    # Stop early if no improvement
    early_stop = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=30,
        restore_best_weights=True,
        verbose=1
    )
    
    callbacks_list = [reduce_lr, early_stop]
    
    # Compile model
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Show model summary
    print("Model created successfully")
    model.summary()
    
    return model, callbacks_list

def save_model(model, filepath):
    """
    Save trained model to file
    """
    model.save(filepath)
    print(f"Model saved to {filepath}")

def load_model(filepath):
    """
    Load model from file - ADD THIS FUNCTION!
    """
    model = keras.models.load_model(filepath)
    print(f"Model loaded from {filepath}")
    return model