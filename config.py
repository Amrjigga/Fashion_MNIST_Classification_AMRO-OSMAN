"""
Configuration file for Fashion-MNIST Classification Project
Modify these settings to customize the training and evaluation
"""

# =============================================================================
# DATASET CONFIGURATION
# =============================================================================

DATASET = {
    'name': 'fashion_mnist',
    'num_classes': 10,
    'image_size': (28, 28),
    'image_channels': 1,
    'total_samples': 70000,
    'train_samples': 60000,
    'test_samples': 10000,
}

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

# =============================================================================
# CNN CONFIGURATION
# =============================================================================

CNN_CONFIG = {
    # Architecture
    'conv_layers': [
        {'filters': 32, 'kernel_size': 3, 'pool_size': 2},
        {'filters': 64, 'kernel_size': 3, 'pool_size': 2},
        {'filters': 64, 'kernel_size': 3, 'pool_size': None},
    ],
    'dense_layers': [
        {'units': 128, 'activation': 'relu', 'dropout': 0.5},
        {'units': 10, 'activation': 'softmax', 'dropout': 0.0},
    ],
    
    # Training parameters
    'optimizer': 'adam',
    'learning_rate': 0.001,
    'loss_function': 'categorical_crossentropy',
    'metrics': ['accuracy'],
    
    # Training strategy
    'epochs': 20,
    'batch_size': 128,
    'validation_split': 0.2,
    'shuffle': True,
    
    # Data normalization
    'normalize_images': True,
    'pixel_range': (0, 255),
    'normalized_range': (0, 1),
}

# =============================================================================
# RANDOM FOREST CONFIGURATION
# =============================================================================

RANDOM_FOREST_CONFIG = {
    # Tree parameters
    'n_estimators': 200,           # Number of trees in the forest
    'max_depth': 30,               # Maximum depth of trees
    'min_samples_split': 5,        # Minimum samples to split a node
    'min_samples_leaf': 2,         # Minimum samples in a leaf node
    'max_features': 'sqrt',        # Features to consider at each split
    
    # Training parameters
    'random_state': 42,            # For reproducibility
    'n_jobs': -1,                  # Use all available cores
    'verbose': 1,                  # Print progress
    
    # Data preprocessing
    'normalize_images': True,      # Normalize to [0, 1]
    'standardize_features': True,  # Apply StandardScaler
    'flatten_images': True,        # Flatten 28x28 to 784-dimensional vector
}

# =============================================================================
# EVALUATION CONFIGURATION
# =============================================================================

EVALUATION_CONFIG = {
    'compute_confusion_matrix': True,
    'compute_per_class_metrics': True,
    'compute_feature_importance': True,
    'save_visualizations': True,
    'visualization_dpi': 300,
    'visualization_format': 'png',
    
    'metrics': [
        'accuracy',
        'precision',
        'recall',
        'f1_score',
        'confusion_matrix',
    ]
}

# =============================================================================
# OUTPUT CONFIGURATION
# =============================================================================

OUTPUT_CONFIG = {
    'results_directory': 'results',
    'models_directory': 'models',
    'data_directory': 'data',
    
    'save_model': True,
    'model_format': 'h5',  # Options: 'h5', 'savedmodel', 'keras'
    
    'save_metrics': True,
    'metrics_format': 'csv',  # Options: 'csv', 'json'
    
    'save_summary': True,
    'summary_format': 'json',
    
    'verbose': True,
    'print_interval': 10,  # Print progress every N epochs/batches
}

# =============================================================================
# VISUALIZATION CONFIGURATION
# =============================================================================

VISUALIZATION_CONFIG = {
    'figsize_small': (8, 6),
    'figsize_medium': (12, 8),
    'figsize_large': (16, 10),
    'figsize_wide': (14, 4),
    
    'font_size_title': 14,
    'font_size_label': 12,
    'font_size_tick': 10,
    
    'colormap_confusion': 'Blues',
    'colormap_feature_importance': 'viridis',
    
    'include_grid': True,
    'grid_alpha': 0.3,
    'grid_axis': 'y',
}

# =============================================================================
# RANDOM SEED (for reproducibility)
# =============================================================================

RANDOM_SEED = 42

# =============================================================================
# ADVANCED OPTIONS (uncomment to use)
# =============================================================================

# Data augmentation for CNN (uncomment to enable)
# DATA_AUGMENTATION = {
#     'rotation_range': 10,
#     'width_shift_range': 0.1,
#     'height_shift_range': 0.1,
#     'horizontal_flip': True,
#     'zoom_range': 0.1,
# }

# Early stopping for CNN (uncomment to enable)
# EARLY_STOPPING = {
#     'monitor': 'val_loss',
#     'patience': 5,
#     'restore_best_weights': True,
# }

# Learning rate scheduling (uncomment to enable)
# LEARNING_RATE_SCHEDULE = {
#     'initial_rate': 0.001,
#     'decay_rate': 0.95,
#     'decay_steps': 1000,
# }

# =============================================================================
# HYPERPARAMETER TUNING RANGES (for grid search, if implemented)
# =============================================================================

CNN_TUNING_RANGES = {
    'epochs': [15, 20, 25],
    'batch_size': [64, 128, 256],
    'learning_rate': [0.0005, 0.001, 0.002],
}

RANDOM_FOREST_TUNING_RANGES = {
    'n_estimators': [100, 150, 200, 250],
    'max_depth': [20, 25, 30, 35],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
}

# =============================================================================
# SUMMARY
# =============================================================================

"""
This configuration file allows you to easily customize the project:

1. DATASET_CONFIGURATION
   - Define dataset properties
   - Class names
   
2. CNN_CONFIGURATION
   - Adjust CNN architecture (filters, kernel sizes, dense layers)
   - Modify training parameters (epochs, batch size)
   - Change optimization settings (optimizer, learning rate)
   
3. RANDOM_FOREST_CONFIGURATION
   - Adjust tree parameters (depth, samples split/leaf)
   - Configure number of trees
   - Set feature selection strategy
   
4. EVALUATION_CONFIGURATION
   - Control which metrics to compute
   - Choose which visualizations to generate
   
5. OUTPUT_CONFIGURATION
   - Specify where to save results
   - Choose model and format for saving
   
6. VISUALIZATION_CONFIGURATION
   - Customize plot sizes and colors
   - Adjust font sizes
   - Configure grid and styling

COMMON MODIFICATIONS:

To increase CNN training time (more epochs):
  CNN_CONFIG['epochs'] = 50

To train more Random Forest trees:
  RANDOM_FOREST_CONFIG['n_estimators'] = 500

To save models in different format:
  OUTPUT_CONFIG['model_format'] = 'savedmodel'

To disable visualizations:
  EVALUATION_CONFIG['save_visualizations'] = False

To change random seed for different train/test split:
  RANDOM_SEED = 123
"""
