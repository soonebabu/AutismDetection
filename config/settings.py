
IMAGE_DIR = "data/images"  
LABEL_FILE = "data/labels.csv"  
OUTPUT_DIR = "results"  

# Model training settings
BATCH_SIZE = 512 
EPOCHS = 200  
LEARNING_RATE = 0.001  # it is Starting learning rate

# Data settings
TRAIN_TEST_SPLIT = 0.2  # 20% for testing so 80/20 split)
RANDOM_SEED = 123  

PCA_VARIANCE = 0.5  # Keep 50% of features half reduction

# MediaPipe face detection settings
MEDIAPIPE_CONFIDENCE = 0.5  # using Detection confidence threshold
MAX_FACES = 1  # Max faces per image

# Debug settings
VERBOSE = True  # Print progress messages
SAVE_PLOTS = True  # Save plots to files