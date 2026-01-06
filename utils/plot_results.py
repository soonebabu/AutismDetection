"""
Plot training results and metrics
"""

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve

def setup_plots():
    """Set plot style"""
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")

def plot_training_history(history):
    """
    Plot accuracy and loss during training
    """
    setup_plots()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Train', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validation', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.set_title('Model Accuracy During Training', fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Train', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validation', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Model Loss During Training', fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/training_history.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_roc_curve(y_true, y_pred_proba, auc_score):
    """
    Plot ROC curve
    """
    setup_plots()
    
    # Calculate ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    
    # Plot ROC curve
    plt.plot(fpr, tpr, color='#FF6B6B', linewidth=3, 
             label=f'ROC Curve (AUC = {auc_score:.3f})')
    
    # Plot random line
    plt.plot([0, 1], [0, 1], color='#4A4A4A', linewidth=2, 
             linestyle='--', label='Random Guess')
    
    # Customize plot
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=13)
    plt.ylabel('True Positive Rate', fontsize=13)
    plt.title('ROC Curve - ASD Detection', fontsize=15, fontweight='bold')
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/roc_curve.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_confusion_matrix(cm):
    """
    Plot confusion matrix
    """
    setup_plots()
    
    plt.figure(figsize=(7, 6))
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                xticklabels=['Non-ASD', 'ASD'],
                yticklabels=['Non-ASD', 'ASD'],
                cbar_kws={'label': 'Count'})
    
    plt.ylabel('True Label', fontsize=13)
    plt.xlabel('Predicted Label', fontsize=13)
    plt.title('Confusion Matrix', fontsize=15, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()