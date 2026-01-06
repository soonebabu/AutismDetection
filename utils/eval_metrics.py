"""
Calculate evaluation metrics
Accuracy, AUC, sensitivity, specificity
"""

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.metrics import confusion_matrix, classification_report

def calculate_metrics(model, X_test, y_test):
    """
    Calculate all evaluation metrics
    """
    print("\n--- Evaluating Model ---")
    
    # Get predictions
    y_pred_proba = model.predict(X_test).flatten()
    y_pred = (y_pred_proba >= 0.5).astype(int)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_pred_proba)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # More metrics
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    
    # Print results
    print("\nRESULTS:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"AUC Score: {auc_score:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"Precision: {precision:.4f}")
    
    print("\nConfusion Matrix:")
    print(f"            Predicted")
    print(f"            No ASD   ASD")
    print(f"Actual No   {tn:4d}    {fp:4d}")
    print(f"Actual ASD  {fn:4d}    {tp:4d}")
    
    # Classification report
    print("\nClassification Report:")
    report = classification_report(y_test, y_pred, target_names=['Non-ASD', 'ASD'])
    print(report)
    
    return {
        'accuracy': accuracy,
        'auc': auc_score,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }