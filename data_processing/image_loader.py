
import os
import cv2
import pandas as pd
import numpy as np

def load_labels(csv_path):
    
    try:
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} labels from {csv_path}")
        return df
    except Exception as e:
        print(f"Error loading labels: {e}")
        return None

def load_single_image(img_path):
   
    if not os.path.exists(img_path):
        print(f"Image not found: {img_path}")
        return None
    
    # Read image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Could not read image: {img_path}")
        return None
    
    # Convert color
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb

def get_all_images(image_dir, label_df):
   
    images = []
    labels = []
    failed = []
    
    print("Loading images...")
    
    for idx, row in label_df.iterrows():
        filename = row['filename']
        label = int(row['label'])
        
        # Build full path
        # Try to find image in autistic or non_autistic folders
        img_path_autistic = os.path.join(image_dir, "autistic", filename)
        img_path_non = os.path.join(image_dir, "non_autistic", filename)
        
        img_path = None
        if os.path.exists(img_path_autistic):
            img_path = img_path_autistic
        elif os.path.exists(img_path_non):
            img_path = img_path_non
        else:
            # Try root directory
            img_path = os.path.join(image_dir, filename)
        
        # Load image
        img = load_single_image(img_path)
        
        if img is not None:
            images.append(img)
            labels.append(label)
        else:
            failed.append(filename)
    
    print(f"Loaded {len(images)} images successfully")
    if failed:
        print(f"Failed to load {len(failed)} images")
    
    return np.array(images), np.array(labels), failed