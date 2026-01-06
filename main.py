import os
import sys
import numpy as np

# Add project folders to path so we can import our modules
sys.path.append('data_processing')
sys.path.append('model') 
sys.path.append('utils')
sys.path.append('config')

# Try to import our project modules
try:
    import config.settings as cfg
    from data_processing.image_loader import load_labels, get_all_images
    from data_processing.landmark_extractor import FaceLandmarkExtractor
    from utils.pca_reducer import reduce_features_pca, apply_pca_transform
    from model.build_model import create_neural_network, save_model
    from model.train_model import prepare_training_data, train_the_model
    from utils.eval_metrics import calculate_metrics
    from utils.plot_results import plot_training_history, plot_roc_curve, plot_confusion_matrix
    from model.build_model import load_model
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

def check_folders():
    """Make sure we have all the folders we need"""
    folders_to_check = ['data/images', 'data', 'results']
    for folder in folders_to_check:
        if not os.path.exists(folder):
            os.makedirs(folder)
            print(f"Made folder: {folder}")

def print_step_header(step_num, step_name):
    """Helper to print step headers nicely"""
    print(f"\n[{step_num}/6] {step_name}")
    print("-" * 50)

def main():
    """
    Main function - runs the whole pipeline from start to finish
    """
    print("=" * 70)
    print("AUTISM DETECTION FROM FACIAL IMAGES - PIPELINE")
    print("=" * 70)
    print("\nStarting up...")
    
    # Step 0: Make sure folders exist
    check_folders()
    
    # Step 1: Load the data
    print_step_header(1, "LOADING DATA")
    
    # Try to load labels file
    labels_df = load_labels(cfg.LABEL_FILE)
    if labels_df is None or labels_df.empty:
        print("ERROR: Could not load labels file or it's empty")
        print(f"Check if file exists: {cfg.LABEL_FILE}")
        return
    
    print(f"Loaded {len(labels_df)} entries from labels file")
    
    # Try to load images
    images, labels, failed_files = get_all_images(cfg.IMAGE_DIR, labels_df)
    
    if len(images) == 0:
        print("ERROR: No images could be loaded")
        print(f"Check images in: {cfg.IMAGE_DIR}")
        print(f"Failed files: {failed_files[:5]}...")  # Show first 5
        return
    
    print(f"Successfully loaded {len(images)} images")
    print(f"Failed to load {len(failed_files)} images")
    
    # Step 2: Extract facial landmarks
    print_step_header(2, "EXTRACTING FACIAL LANDMARKS")
    
    # Initialize the face landmark extractor
    print(f"Setting up face landmark extractor with confidence {cfg.MEDIAPIPE_CONFIDENCE}")
    extractor = FaceLandmarkExtractor(confidence=cfg.MEDIAPIPE_CONFIDENCE)
    
    # Process all images to get landmarks
    features, failed_indices = extractor.process_images(images)
    
    # Update labels to remove failed extractions
    if len(failed_indices) > 0:
        # Create a mask to keep only successful extractions
        keep_mask = np.ones(len(labels), dtype=bool)
        for idx in failed_indices:
            keep_mask[idx] = False
        
        labels = labels[keep_mask]
        print(f"Removed {len(failed_indices)} failed landmark extractions")
    
    print(f"Final dataset size: {len(features)} samples")
    print(f"Features per sample: {features.shape[1]}")
    
    # Step 3: Reduce features with PCA
    print_step_header(3, "REDUCING FEATURES WITH PCA")
    
    print(f"Applying PCA to keep {cfg.PCA_VARIANCE*100}% of variance")
    features_reduced, pca_model = reduce_features_pca(features, cfg.PCA_VARIANCE)
    
    # Step 4: Prepare training data
    print_step_header(4, "PREPARING TRAINING DATA")
    
    X_train, X_test, y_train, y_test = prepare_training_data(
        features_reduced, labels,
        test_size=cfg.TRAIN_TEST_SPLIT,
        random_seed=cfg.RANDOM_SEED
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Step 5: Build and train model
    print_step_header(5, "BUILDING AND TRAINING MODEL")
    
    print("Creating neural network model...")
    input_size = X_train.shape[1]
    model, callbacks_list = create_neural_network(
        input_size=input_size,
        learning_rate=cfg.LEARNING_RATE
    )
    
    print(f"\nTraining model for {cfg.EPOCHS} epochs...")
    print(f"Batch size: {cfg.BATCH_SIZE}")
    print(f"Learning rate: {cfg.LEARNING_RATE}")
    
    history = train_the_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        callbacks_list=callbacks_list,
        batch_size=cfg.BATCH_SIZE,
        epochs=cfg.EPOCHS,
        validation_split=0.2
    )
    
    # Step 6: Evaluate the model
    print_step_header(6, "EVALUATING MODEL")
    
    results = calculate_metrics(model, X_test, y_test)
    
    # Generate plots
    print("\nGenerating plots...")
    try:
        plot_training_history(history)
        plot_roc_curve(y_test, results['y_pred_proba'], results['auc'])
        plot_confusion_matrix(results['confusion_matrix'])
        print("Plots generated successfully")
    except Exception as plot_error:
        print(f"Warning: Could not generate plots: {plot_error}")
    
    # Save everything
    print("\nSaving models and results...")
    try:
        save_model(model, "results/asd_detection_model.h5")
        
        # Save PCA model
        import pickle
        with open("results/pca_model.pkl", "wb") as pca_file:
            pickle.dump(pca_model, pca_file)
        
        # Save results to a text file
        with open("results/final_results.txt", "w") as results_file:
            results_file.write("AUTISM DETECTION RESULTS\n")
            results_file.write("=" * 50 + "\n")
            results_file.write(f"Accuracy: {results['accuracy']:.4f}\n")
            results_file.write(f"AUC Score: {results['auc']:.4f}\n")
            results_file.write(f"Sensitivity: {results['sensitivity']:.4f}\n")
            results_file.write(f"Specificity: {results['specificity']:.4f}\n")
            results_file.write(f"Precision: {results['precision']:.4f}\n")
            results_file.write("\nDataset Info:\n")
            results_file.write(f"Total samples: {len(features)}\n")
            results_file.write(f"Training samples: {X_train.shape[0]}\n")
            results_file.write(f"Test samples: {X_test.shape[0]}\n")
        
        print("Models and results saved to 'results/' folder")
        
    except Exception as save_error:
        print(f"Error saving files: {save_error}")
    
    # Final summary
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    
    print(f"\nFinal Model Performance:")
    print(f"  Accuracy:  {results['accuracy']:.4f}")
    print(f"  AUC Score: {results['auc']:.4f}")
    print(f"  Sensitivity: {results['sensitivity']:.4f}")
    print(f"  Specificity: {results['specificity']:.4f}")
    
    print(f"\nFiles saved:")
    print(f"  Model: results/asd_detection_model.h5")
    print(f"  PCA model: results/pca_model.pkl")
    print(f"  Results: results/final_results.txt")
    print(f"  Plots: results/training_history.png, results/roc_curve.png, etc.")
    
    print("\nTo predict a single image, run:")
    print("  predict_single_image('path/to/your/image.jpg')")

def predict_single_image(image_path):
    """
    Predict ASD for a single image
    Useful for testing after training
    """
    print("\n" + "=" * 50)
    print("PREDICT SINGLE IMAGE")
    print("=" * 50)
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"ERROR: Image not found at {image_path}")
        return None
    
    # Load the image
    try:
        import cv2
        img = cv2.imread(image_path)
        if img is None:
            print(f"ERROR: Could not read image {image_path}")
            return None
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        print(f"Loaded image: {os.path.basename(image_path)}")
        print(f"Image size: {img.shape}")
        
    except Exception as img_error:
        print(f"Error loading image: {img_error}")
        return None
    
    # Try to load trained models
    model_path = "results/asd_detection_model.h5"
    pca_path = "results/pca_model.pkl"
    
    if not os.path.exists(model_path) or not os.path.exists(pca_path):
        print("ERROR: Trained models not found!")
        print("You need to run main() first to train the model.")
        print(f"Check if these files exist:")
        print(f"  - {model_path}")
        print(f"  - {pca_path}")
        return None
    
    try:
        # Load the trained model
        model = load_model(model_path)
        
        # Load PCA model
        import pickle
        with open(pca_path, "rb") as pca_file:
            pca = pickle.load(pca_file)
        
        print("Loaded trained models successfully")
        
    except Exception as model_error:
        print(f"Error loading models: {model_error}")
        return None
    
    # Extract landmarks
    print("\nExtracting facial landmarks...")
    extractor = FaceLandmarkExtractor()
    landmarks = extractor.extract_landmarks(img_rgb)
    
    if landmarks is None:
        print("ERROR: Could not extract facial landmarks")
        print("Make sure there's a clear face in the image")
        return None
    
    print(f"Extracted {len(landmarks)} facial features")
    
    # Apply PCA transformation
    landmarks_reshaped = landmarks.reshape(1, -1)
    landmarks_reduced = apply_pca_transform(pca, landmarks_reshaped)
    
    # Make prediction
    print("\nMaking prediction...")
    try:
        prediction_score = model.predict(landmarks_reduced, verbose=0)[0][0]
        
        # Determine result
        if prediction_score >= 0.5:
            result = "AUTISTIC"
            confidence = prediction_score
        else:
            result = "NON-AUTISTIC" 
            confidence = 1 - prediction_score
        
        # Display results
        print("\n" + "-" * 40)
        print("PREDICTION RESULTS:")
        print("-" * 40)
        print(f"Image: {os.path.basename(image_path)}")
        print(f"Prediction: {result}")
        print(f"Confidence: {confidence:.2%}")
        print(f"Raw score: {prediction_score:.4f}")
        print("-" * 40)
        
        return prediction_score
        
    except Exception as pred_error:
        print(f"Error making prediction: {pred_error}")
        return None

def quick_test():
    """
    Quick test function to check if everything works
    """
    print("\nRunning quick test...")
    
    # Check if we can import everything
    print("1. Checking imports... ", end="")
    try:
        import config.settings
        print("OK")
    except:
        print("FAILED")
    
    # Check folders
    print("2. Checking folders... ", end="")
    check_folders()
    print("OK")
    
    # Check if we have basic requirements
    print("3. Checking requirements...")
    try:
        import tensorflow as tf
        print(f"  TensorFlow: {tf.__version__} - OK")
    except:
        print("  TensorFlow: NOT FOUND")
    
    try:
        import cv2
        print(f"  OpenCV: {cv2.__version__} - OK")
    except:
        print("  OpenCV: NOT FOUND")
    
    print("\nQuick test completed!")

if __name__ == "__main__":
    # Check command line arguments
    import argparse
    
    parser = argparse.ArgumentParser(description='Autism Detection from Facial Images')
    parser.add_argument('--train', action='store_true', help='Train the model (default)')
    parser.add_argument('--predict', type=str, help='Predict a single image')
    parser.add_argument('--test', action='store_true', help='Run quick test')
    parser.add_argument('--help-custom', action='store_true', help='Show custom help')
    
    args = parser.parse_args()
    
    if args.help_custom:
        print("\nUSAGE:")
        print("  python main.py --train          # Train the model (default)")
        print("  python main.py --predict image.jpg  # Predict single image")
        print("  python main.py --test           # Run quick test")
        print("  python main.py --help-custom    # Show this help")
        print("\nDEFAULT (no arguments): Runs training pipeline")
        
    elif args.predict:
        # Predict a single image
        predict_single_image(args.predict)
        
    elif args.test:
        # Run quick test
        quick_test()
        
    else:
        # Default: run the full training pipeline
        main()