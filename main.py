"""
Fashion-MNIST Classification: CNN vs Random Forest
This script implements and compares two classifiers on the Fashion-MNIST dataset:
1. Convolutional Neural Network (CNN) using TensorFlow/Keras
2. Random Forest Classifier (optimized)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, classification_report
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import time
import json
from pathlib import Path

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Create output directories
Path('results').mkdir(exist_ok=True)
Path('models').mkdir(exist_ok=True)

# Fashion-MNIST class names
CLASS_NAMES = [
    'T-shirt/top',
    'Trouser',
    'Pullover',
    'Dress',
    'Coat',
    'Sandal',
    'Shirt',
    'Sneaker',
    'Bag',
    'Ankle boot'
]

print("=" * 80)
print("FASHION-MNIST CLASSIFICATION PROJECT")
print("Comparing CNN and Random Forest Classifiers")
print("=" * 80)

# ============================================================================
# 1. LOAD AND EXPLORE FASHION-MNIST DATASET
# ============================================================================
print("\n[1] Loading Fashion-MNIST Dataset...")
(X_train, y_train), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()

print(f"Training set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")
print(f"Number of classes: {len(CLASS_NAMES)}")
print(f"Image dimensions: 28x28 pixels (grayscale)")
print(f"Pixel value range: {X_train.min()} - {X_train.max()}")
print(f"Total images: {len(X_train) + len(X_test)}")

# Dataset statistics
print(f"\nTraining set class distribution:")
unique, counts = np.unique(y_train, return_counts=True)
for cls, count in zip(unique, counts):
    print(f"  {CLASS_NAMES[cls]}: {count} images")

# Visualize dataset
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
fig.suptitle('Fashion-MNIST Dataset - Sample Images', fontsize=16, fontweight='bold')
for i in range(10):
    ax = axes[i // 5, i % 5]
    ax.imshow(X_train[i], cmap='gray')
    ax.set_title(CLASS_NAMES[y_train[i]], fontsize=10)
    ax.axis('off')
plt.tight_layout()
plt.savefig('results/01_dataset_samples.png', dpi=300, bbox_inches='tight')
print("\nDataset sample visualization saved to results/01_dataset_samples.png")

# ============================================================================
# 2. PREPROCESS DATA FOR BOTH CLASSIFIERS
# ============================================================================
print("\n[2] Preprocessing Data...")

# Normalize pixel values to [0, 1]
X_train_normalized = X_train.astype('float32') / 255.0
X_test_normalized = X_test.astype('float32') / 255.0

# For Random Forest: Flatten images
X_train_flat = X_train_normalized.reshape(X_train_normalized.shape[0], -1)
X_test_flat = X_test_normalized.reshape(X_test_normalized.shape[0], -1)

# For CNN: Keep as 28x28 and add channel dimension
X_train_cnn = X_train_normalized[..., np.newaxis]
X_test_cnn = X_test_normalized[..., np.newaxis]

# One-hot encode labels for CNN
y_train_categorical = keras.utils.to_categorical(y_train, 10)
y_test_categorical = keras.utils.to_categorical(y_test, 10)

print(f"CNN input shape: {X_train_cnn.shape}")
print(f"Random Forest input shape: {X_train_flat.shape}")
print("Data preprocessing completed.")

# ============================================================================
# 3. IMPLEMENT AND TRAIN CNN CLASSIFIER
# ============================================================================
print("\n[3] Training Convolutional Neural Network (CNN)...")
print("-" * 80)

# Build CNN model
cnn_model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

# Compile model
cnn_model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("CNN Architecture:")
cnn_model.summary()

# Train CNN
cnn_start_time = time.time()
history = cnn_model.fit(
    X_train_cnn, y_train_categorical,
    epochs=20,
    batch_size=128,
    validation_split=0.2,
    verbose=1
)
cnn_training_time = time.time() - cnn_start_time

print(f"\nCNN Training completed in {cnn_training_time:.2f} seconds")

# Save CNN model
cnn_model.save('models/cnn_model.h5')
print("CNN model saved to models/cnn_model.h5")

# Plot training history
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].plot(history.history['accuracy'], label='Training Accuracy')
axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
axes[0].set_title('CNN - Accuracy', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['loss'], label='Training Loss')
axes[1].plot(history.history['val_loss'], label='Validation Loss')
axes[1].set_title('CNN - Loss', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/02_cnn_training_history.png', dpi=300, bbox_inches='tight')
print("Training history saved to results/02_cnn_training_history.png")

# Predictions with CNN
print("\nGenerating CNN predictions...")
y_train_pred_cnn_probs = cnn_model.predict(X_train_cnn, verbose=0)
y_train_pred_cnn = np.argmax(y_train_pred_cnn_probs, axis=1)

y_test_pred_cnn_probs = cnn_model.predict(X_test_cnn, verbose=0)
y_test_pred_cnn = np.argmax(y_test_pred_cnn_probs, axis=1)

# ============================================================================
# 4. IMPLEMENT AND TRAIN RANDOM FOREST CLASSIFIER
# ============================================================================
print("\n[4] Training Random Forest Classifier...")
print("-" * 80)

# Standardize features for Random Forest
scaler = StandardScaler()
X_train_flat_scaled = scaler.fit_transform(X_train_flat)
X_test_flat_scaled = scaler.transform(X_test_flat)

# Train Random Forest (optimized hyperparameters)
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=30,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

rf_start_time = time.time()
rf_model.fit(X_train_flat_scaled, y_train)
rf_training_time = time.time() - rf_start_time

print(f"\nRandom Forest Training completed in {rf_training_time:.2f} seconds")

# Predictions with Random Forest
y_train_pred_rf = rf_model.predict(X_train_flat_scaled)
y_test_pred_rf = rf_model.predict(X_test_flat_scaled)

# Feature importance analysis
feature_importance = rf_model.feature_importances_
feature_importance_reshaped = feature_importance.reshape(28, 28)

fig, ax = plt.subplots(figsize=(8, 8))
sns.heatmap(feature_importance_reshaped, cmap='viridis', ax=ax, cbar_kws={'label': 'Importance'})
ax.set_title('Random Forest - Feature Importance Heatmap', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('results/03_rf_feature_importance.png', dpi=300, bbox_inches='tight')
print("Feature importance heatmap saved to results/03_rf_feature_importance.png")

# ============================================================================
# 5. EVALUATE CLASSIFIERS - CONFUSION MATRICES
# ============================================================================
print("\n[5] Generating Confusion Matrices...")
print("-" * 80)

# CNN Confusion Matrices
cm_train_cnn = confusion_matrix(y_train, y_train_pred_cnn)
cm_test_cnn = confusion_matrix(y_test, y_test_pred_cnn)

# Random Forest Confusion Matrices
cm_train_rf = confusion_matrix(y_train, y_train_pred_rf)
cm_test_rf = confusion_matrix(y_test, y_test_pred_rf)

# Plot confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(16, 14))
fig.suptitle('Confusion Matrices: CNN vs Random Forest', fontsize=16, fontweight='bold')

# CNN Train
sns.heatmap(cm_train_cnn, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0],
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar_kws={'label': 'Count'})
axes[0, 0].set_title('CNN - Training Set', fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel('True Label')

# CNN Test
sns.heatmap(cm_test_cnn, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1],
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar_kws={'label': 'Count'})
axes[0, 1].set_title('CNN - Test Set', fontsize=12, fontweight='bold')
axes[0, 1].set_ylabel('True Label')

# Random Forest Train
sns.heatmap(cm_train_rf, annot=True, fmt='d', cmap='Greens', ax=axes[1, 0],
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar_kws={'label': 'Count'})
axes[1, 0].set_title('Random Forest - Training Set', fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('True Label')
axes[1, 0].set_xlabel('Predicted Label')

# Random Forest Test
sns.heatmap(cm_test_rf, annot=True, fmt='d', cmap='Greens', ax=axes[1, 1],
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar_kws={'label': 'Count'})
axes[1, 1].set_title('Random Forest - Test Set', fontsize=12, fontweight='bold')
axes[1, 1].set_ylabel('True Label')
axes[1, 1].set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('results/04_confusion_matrices.png', dpi=300, bbox_inches='tight')
print("Confusion matrices saved to results/04_confusion_matrices.png")

# ============================================================================
# 6. COMPUTE PRECISION, RECALL, AND F1-SCORE
# ============================================================================
print("\n[6] Computing Precision, Recall, and F1-Score...")
print("-" * 80)

# CNN Metrics
precision_train_cnn, recall_train_cnn, f1_train_cnn, _ = precision_recall_fscore_support(
    y_train, y_train_pred_cnn, average='weighted'
)
precision_test_cnn, recall_test_cnn, f1_test_cnn, _ = precision_recall_fscore_support(
    y_test, y_test_pred_cnn, average='weighted'
)

# Random Forest Metrics
precision_train_rf, recall_train_rf, f1_train_rf, _ = precision_recall_fscore_support(
    y_train, y_train_pred_rf, average='weighted'
)
precision_test_rf, recall_test_rf, f1_test_rf, _ = precision_recall_fscore_support(
    y_test, y_test_pred_rf, average='weighted'
)

# Create metrics comparison table
metrics_data = {
    'Classifier': ['CNN', 'CNN', 'Random Forest', 'Random Forest'],
    'Dataset': ['Train', 'Test', 'Train', 'Test'],
    'Accuracy': [
        np.mean(y_train == y_train_pred_cnn),
        np.mean(y_test == y_test_pred_cnn),
        np.mean(y_train == y_train_pred_rf),
        np.mean(y_test == y_test_pred_rf)
    ],
    'Precision': [precision_train_cnn, precision_test_cnn, precision_train_rf, precision_test_rf],
    'Recall': [recall_train_cnn, recall_test_cnn, recall_train_rf, recall_test_rf],
    'F1-Score': [f1_train_cnn, f1_test_cnn, f1_train_rf, f1_test_rf]
}

metrics_df = pd.DataFrame(metrics_data)
print("\nMetrics Summary:")
print(metrics_df.to_string(index=False))

# Save metrics to CSV
metrics_df.to_csv('results/05_metrics_summary.csv', index=False)
print("\nMetrics saved to results/05_metrics_summary.csv")

# ============================================================================
# 7. PER-CLASS METRICS FOR DETAILED ANALYSIS
# ============================================================================
print("\n[7] Computing Per-Class Metrics...")
print("-" * 80)

# CNN per-class metrics
_, _, _, support_cnn = precision_recall_fscore_support(y_test, y_test_pred_cnn, average=None)
precision_per_class_cnn, recall_per_class_cnn, f1_per_class_cnn, _ = precision_recall_fscore_support(
    y_test, y_test_pred_cnn, average=None
)

# Random Forest per-class metrics
precision_per_class_rf, recall_per_class_rf, f1_per_class_rf, _ = precision_recall_fscore_support(
    y_test, y_test_pred_rf, average=None
)

# Create detailed per-class table
per_class_data = {
    'Class': CLASS_NAMES,
    'CNN_Precision': precision_per_class_cnn,
    'CNN_Recall': recall_per_class_cnn,
    'CNN_F1': f1_per_class_cnn,
    'RF_Precision': precision_per_class_rf,
    'RF_Recall': recall_per_class_rf,
    'RF_F1': f1_per_class_rf,
    'Support': support_cnn
}

per_class_df = pd.DataFrame(per_class_data)
print("\nPer-Class Metrics (Test Set):")
print(per_class_df.to_string(index=False))

# Save per-class metrics
per_class_df.to_csv('results/06_per_class_metrics.csv', index=False)
print("\nPer-class metrics saved to results/06_per_class_metrics.csv")

# ============================================================================
# 8. IDENTIFY WORST PERFORMING CLASSES
# ============================================================================
print("\n[8] Analyzing Worst Performing Classes...")
print("-" * 80)

# Find worst performing classes for each classifier
cnn_worst_f1_idx = np.argsort(f1_per_class_cnn)[:3]
rf_worst_f1_idx = np.argsort(f1_per_class_rf)[:3]

print("\nCNN - 3 Worst Performing Classes:")
for idx in cnn_worst_f1_idx:
    print(f"  {CLASS_NAMES[idx]}: F1-Score = {f1_per_class_cnn[idx]:.4f}, "
          f"Precision = {precision_per_class_cnn[idx]:.4f}, Recall = {recall_per_class_cnn[idx]:.4f}")

print("\nRandom Forest - 3 Worst Performing Classes:")
for idx in rf_worst_f1_idx:
    print(f"  {CLASS_NAMES[idx]}: F1-Score = {f1_per_class_rf[idx]:.4f}, "
          f"Precision = {precision_per_class_rf[idx]:.4f}, Recall = {recall_per_class_rf[idx]:.4f}")

# Visualize per-class performance
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# CNN per-class F1
x_pos = np.arange(len(CLASS_NAMES))
axes[0].bar(x_pos, f1_per_class_cnn, color='skyblue')
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
axes[0].set_title('CNN - F1-Score per Class (Test Set)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('F1-Score')
axes[0].set_ylim([0, 1])
axes[0].grid(True, alpha=0.3, axis='y')

# Random Forest per-class F1
axes[1].bar(x_pos, f1_per_class_rf, color='lightgreen')
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
axes[1].set_title('Random Forest - F1-Score per Class (Test Set)', fontsize=12, fontweight='bold')
axes[1].set_ylabel('F1-Score')
axes[1].set_ylim([0, 1])
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/07_per_class_f1_scores.png', dpi=300, bbox_inches='tight')
print("\nPer-class F1-score visualization saved to results/07_per_class_f1_scores.png")

# ============================================================================
# 9. CLASSIFICATION ERRORS ANALYSIS
# ============================================================================
print("\n[9] Analyzing Classification Errors...")
print("-" * 80)

# Identify misclassified samples
cnn_errors = y_test != y_test_pred_cnn
rf_errors = y_test != y_test_pred_rf

print(f"\nCNN - Total misclassifications in test set: {np.sum(cnn_errors)}")
print(f"Random Forest - Total misclassifications in test set: {np.sum(rf_errors)}")

# Analyze confusion patterns
print("\nCommon misclassifications for CNN (top 5):")
cnn_report = classification_report(y_test, y_test_pred_cnn, target_names=CLASS_NAMES, output_dict=True)
cnn_worst_classes = sorted(cnn_report.items(), key=lambda x: x[1]['f1-score'] if isinstance(x[1], dict) else 0)[:5]
for cls_name, metrics in cnn_worst_classes:
    if isinstance(metrics, dict):
        print(f"  {cls_name}: F1={metrics['f1-score']:.4f}, Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}")

print("\nCommon misclassifications for Random Forest (top 5):")
rf_report = classification_report(y_test, y_test_pred_rf, target_names=CLASS_NAMES, output_dict=True)
rf_worst_classes = sorted(rf_report.items(), key=lambda x: x[1]['f1-score'] if isinstance(x[1], dict) else 0)[:5]
for cls_name, metrics in rf_worst_classes:
    if isinstance(metrics, dict):
        print(f"  {cls_name}: F1={metrics['f1-score']:.4f}, Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}")

# ============================================================================
# 10. TRAINING TIME COMPARISON
# ============================================================================
print("\n[10] Training Time Comparison...")
print("-" * 80)

time_data = {
    'Classifier': ['CNN', 'Random Forest'],
    'Training Time (seconds)': [cnn_training_time, rf_training_time],
    'Training Time (minutes)': [cnn_training_time / 60, rf_training_time / 60]
}

time_df = pd.DataFrame(time_data)
print("\nTraining Time Summary:")
print(time_df.to_string(index=False))

# Plot training times
fig, ax = plt.subplots(figsize=(8, 6))
classifiers = time_df['Classifier']
times = time_df['Training Time (seconds)']
colors = ['#FF6B6B', '#4ECDC4']
bars = ax.bar(classifiers, times, color=colors, edgecolor='black', linewidth=2)

# Add value labels on bars
for bar, time in zip(bars, times):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{time:.2f}s\n({time/60:.2f}m)',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_ylabel('Training Time (seconds)', fontsize=12, fontweight='bold')
ax.set_title('Training Time Comparison: CNN vs Random Forest', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('results/08_training_time_comparison.png', dpi=300, bbox_inches='tight')
print("\nTraining time comparison saved to results/08_training_time_comparison.png")

# ============================================================================
# 11. FINAL COMPARISON AND SUMMARY
# ============================================================================
print("\n[11] Final Summary and Recommendations...")
print("=" * 80)

cnn_test_accuracy = np.mean(y_test == y_test_pred_cnn)
rf_test_accuracy = np.mean(y_test == y_test_pred_rf)

print(f"\nTest Set Accuracy:")
print(f"  CNN:           {cnn_test_accuracy:.4f} ({cnn_test_accuracy*100:.2f}%)")
print(f"  Random Forest: {rf_test_accuracy:.4f} ({rf_test_accuracy*100:.2f}%)")

print(f"\nTraining Time:")
print(f"  CNN:           {cnn_training_time:.2f} seconds ({cnn_training_time/60:.2f} minutes)")
print(f"  Random Forest: {rf_training_time:.2f} seconds ({rf_training_time/60:.2f} minutes)")

# Create comprehensive comparison visualization
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

# Accuracy comparison
ax1 = fig.add_subplot(gs[0, 0])
classifiers = ['CNN', 'Random\nForest']
train_acc = [np.mean(y_train == y_train_pred_cnn), np.mean(y_train == y_train_pred_rf)]
test_acc = [cnn_test_accuracy, rf_test_accuracy]
x = np.arange(len(classifiers))
width = 0.35
ax1.bar(x - width/2, train_acc, width, label='Train', color='skyblue')
ax1.bar(x + width/2, test_acc, width, label='Test', color='orange')
ax1.set_ylabel('Accuracy', fontweight='bold')
ax1.set_title('Accuracy Comparison', fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(classifiers)
ax1.legend()
ax1.set_ylim([0, 1])
ax1.grid(True, alpha=0.3, axis='y')

# Precision comparison
ax2 = fig.add_subplot(gs[0, 1])
train_prec = [precision_train_cnn, precision_train_rf]
test_prec = [precision_test_cnn, precision_test_rf]
ax2.bar(x - width/2, train_prec, width, label='Train', color='lightgreen')
ax2.bar(x + width/2, test_prec, width, label='Test', color='lightcoral')
ax2.set_ylabel('Precision', fontweight='bold')
ax2.set_title('Precision Comparison', fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(classifiers)
ax2.legend()
ax2.set_ylim([0, 1])
ax2.grid(True, alpha=0.3, axis='y')

# Recall comparison
ax3 = fig.add_subplot(gs[0, 2])
train_rec = [recall_train_cnn, recall_train_rf]
test_rec = [recall_test_cnn, recall_test_rf]
ax3.bar(x - width/2, train_rec, width, label='Train', color='lightyellow')
ax3.bar(x + width/2, test_rec, width, label='Test', color='plum')
ax3.set_ylabel('Recall', fontweight='bold')
ax3.set_title('Recall Comparison', fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(classifiers)
ax3.legend()
ax3.set_ylim([0, 1])
ax3.grid(True, alpha=0.3, axis='y')

# F1-Score comparison
ax4 = fig.add_subplot(gs[1, 0])
train_f1 = [f1_train_cnn, f1_train_rf]
test_f1 = [f1_test_cnn, f1_test_rf]
ax4.bar(x - width/2, train_f1, width, label='Train', color='lightblue')
ax4.bar(x + width/2, test_f1, width, label='Test', color='khaki')
ax4.set_ylabel('F1-Score', fontweight='bold')
ax4.set_title('F1-Score Comparison', fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(classifiers)
ax4.legend()
ax4.set_ylim([0, 1])
ax4.grid(True, alpha=0.3, axis='y')

# Training time
ax5 = fig.add_subplot(gs[1, 1])
times = [cnn_training_time, rf_training_time]
colors = ['#FF6B6B', '#4ECDC4']
ax5.bar(classifiers, times, color=colors, edgecolor='black', linewidth=2)
ax5.set_ylabel('Time (seconds)', fontweight='bold')
ax5.set_title('Training Time Comparison', fontweight='bold')
ax5.grid(True, alpha=0.3, axis='y')
for i, (c, t) in enumerate(zip(classifiers, times)):
    ax5.text(i, t, f'{t:.0f}s', ha='center', va='bottom', fontweight='bold')

# Model complexity
ax6 = fig.add_subplot(gs[1, 2])
ax6.axis('off')
summary_text = f"""
RECOMMENDATION SUMMARY

Performance Winner: CNN
• Test Accuracy: {cnn_test_accuracy*100:.2f}%
  (vs {rf_test_accuracy*100:.2f}% for RF)

Speed: Random Forest
• Training Time: {rf_training_time:.1f}s
  (vs {cnn_training_time:.1f}s for CNN)

Overall Recommendation:
CNN for production deployment
• Superior accuracy: +{(cnn_test_accuracy-rf_test_accuracy)*100:.2f}%
• Handles complex patterns better
• Production inference is fast

Use Random Forest if:
• Training speed is critical
• Interpretability is required
"""
ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes, fontsize=10,
        verticalalignment='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.suptitle('Comprehensive Classifier Comparison: CNN vs Random Forest', 
             fontsize=14, fontweight='bold', y=0.995)
plt.savefig('results/09_comprehensive_comparison.png', dpi=300, bbox_inches='tight')
print("\nComprehensive comparison saved to results/09_comprehensive_comparison.png")

# ============================================================================
# 12. SAVE DETAILED RESULTS TO JSON
# ============================================================================
print("\n[12] Saving Detailed Results...")

results_summary = {
    "project": "Fashion-MNIST Classification",
    "dataset": {
        "name": "Fashion-MNIST",
        "total_images": int(len(X_train) + len(X_test)),
        "training_images": int(len(X_train)),
        "test_images": int(len(X_test)),
        "image_size": [28, 28],
        "number_of_classes": 10,
        "classes": CLASS_NAMES
    },
    "cnn": {
        "architecture": "Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool -> Conv2D(64) -> Dense(128) -> Dense(10)",
        "parameters": {
            "epochs": 20,
            "batch_size": 128,
            "optimizer": "adam",
            "loss": "categorical_crossentropy"
        },
        "training_time_seconds": float(cnn_training_time),
        "training_time_minutes": float(cnn_training_time / 60),
        "performance": {
            "train_accuracy": float(np.mean(y_train == y_train_pred_cnn)),
            "test_accuracy": float(cnn_test_accuracy),
            "train_precision": float(precision_train_cnn),
            "test_precision": float(precision_test_cnn),
            "train_recall": float(recall_train_cnn),
            "test_recall": float(recall_test_cnn),
            "train_f1": float(f1_train_cnn),
            "test_f1": float(f1_test_cnn)
        }
    },
    "random_forest": {
        "parameters": {
            "n_estimators": 200,
            "max_depth": 30,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "max_features": "sqrt"
        },
        "training_time_seconds": float(rf_training_time),
        "training_time_minutes": float(rf_training_time / 60),
        "performance": {
            "train_accuracy": float(np.mean(y_train == y_train_pred_rf)),
            "test_accuracy": float(rf_test_accuracy),
            "train_precision": float(precision_train_rf),
            "test_precision": float(precision_test_rf),
            "train_recall": float(recall_train_rf),
            "test_recall": float(recall_test_rf),
            "train_f1": float(f1_train_rf),
            "test_f1": float(f1_test_rf)
        }
    },
    "comparison": {
        "accuracy_difference": float(cnn_test_accuracy - rf_test_accuracy),
        "faster_training_classifier": "Random Forest",
        "training_time_difference_seconds": float(cnn_training_time - rf_training_time),
        "recommended_classifier": "CNN",
        "recommendation_reason": "CNN provides superior accuracy and better handles complex visual patterns in fashion images"
    }
}

with open('results/10_results_summary.json', 'w') as f:
    json.dump(results_summary, f, indent=4)

print("Results summary saved to results/10_results_summary.json")

# ============================================================================
# 13. FINAL OUTPUT
# ============================================================================
print("\n" + "=" * 80)
print("FASHION-MNIST CLASSIFICATION PROJECT COMPLETED")
print("=" * 80)
print("\nGenerated outputs:")
print("  1. Dataset visualization: results/01_dataset_samples.png")
print("  2. CNN training history: results/02_cnn_training_history.png")
print("  3. RF feature importance: results/03_rf_feature_importance.png")
print("  4. Confusion matrices: results/04_confusion_matrices.png")
print("  5. Metrics summary: results/05_metrics_summary.csv")
print("  6. Per-class metrics: results/06_per_class_metrics.csv")
print("  7. Per-class F1 scores: results/07_per_class_f1_scores.png")
print("  8. Training time comparison: results/08_training_time_comparison.png")
print("  9. Comprehensive comparison: results/09_comprehensive_comparison.png")
print(" 10. Results summary: results/10_results_summary.json")
print("\nModels saved:")
print("  - CNN model: models/cnn_model.h5")
print("\n" + "=" * 80)
