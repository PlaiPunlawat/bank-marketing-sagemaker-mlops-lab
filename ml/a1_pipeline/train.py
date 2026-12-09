"""
Custom training script for bank marketing classification
Compatible with SageMaker Pipeline and adapted from train_&_deploy_ml.ipynb
"""

import os
import sys
import pandas as pd
import numpy as np
import json
import joblib
import argparse

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

import warnings
warnings.filterwarnings('ignore')


def train_model(model_type, hyperparameters, X_train, y_train):
    """Train model based on type and hyperparameters"""

    if model_type == 'logistic-regression':
        model = LogisticRegression(
            C = hyperparameters.get('C', 1.0),
            random_state = 42,
            max_iter = hyperparameters.get('max_iter', 2000),
            class_weight = 'balanced',
            solver = hyperparameters.get('solver', 'liblinear')
        )
    elif model_type == 'decision-tree':
        model = DecisionTreeClassifier(
            max_depth = hyperparameters.get('max_depth', 8),
            min_samples_split = hyperparameters.get('min_samples_split', 20),
            min_samples_leaf = hyperparameters.get('min_samples_leaf', 10),
            max_features = hyperparameters.get('max_features', 'sqrt'),
            class_weight = 'balanced',
            criterion = hyperparameters.get('criterion', 'gini'),
            random_state = 42
        )
    else:  # default to random forest
        model = RandomForestClassifier(
            n_estimators = hyperparameters.get('n_estimators', 100),
            max_depth = hyperparameters.get('max_depth', 15),
            min_samples_leaf = hyperparameters.get('min_samples_leaf', 4),
            min_samples_split = hyperparameters.get('min_samples_split', 10),
            max_features = hyperparameters.get('max_features', 'sqrt'),
            random_state = 42,
            n_jobs = -1
        )

    print(f"Training {model_type} model with parameters: {hyperparameters}")
    model.fit(X_train, y_train)

    return model

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Model hyperparameters
    parser.add_argument('--model_type', type = str, default = 'random-forest')
    parser.add_argument('--n_estimators', type = int, default = 100)
    parser.add_argument('--max_depth', type = int, default = 15)
    parser.add_argument('--min_samples_leaf', type = int, default = 4)
    parser.add_argument('--min_samples_split', type = int, default = 10)
    parser.add_argument('--max_features', type = str, default = 'sqrt')
    parser.add_argument('--C', type = float, default = 1.0)
    parser.add_argument('--max_iter', type = int, default = 2000)
    parser.add_argument('--solver', type = str, default = 'liblinear')
    parser.add_argument('--criterion', type = str, default = 'gini')

    # SageMaker paths
    parser.add_argument('--model-dir', type = str, default = os.environ.get('SM_MODEL_DIR'))
    parser.add_argument('--train', type = str, default = os.environ.get('SM_CHANNEL_TRAIN'))
    # parser.add_argument('--validation', type = str, default = os.environ.get('SM_CHANNEL_VALIDATION'))
    parser.add_argument('--preprocessor', type = str, default = os.environ.get('SM_CHANNEL_PREPROCESSOR'))

    args, _ = parser.parse_known_args()

    print(f"Model directory: {args.model_dir}")
    print(f"Train directory: {args.train}")
    # print(f"Validation directory: {args.validation}")

    # Load training data
    train_df = pd.read_csv(os.path.join(args.train, 'train.csv'), header=None)
    y_train = train_df.iloc[:, 0].values  # Target
    X_train = train_df.iloc[:, 1:].values  # Features

    print(f"Training data shape: {X_train.shape}")
    print(f"Target distribution - Train: {np.bincount(y_train.astype(int))}")

    # Prepare hyperparameters
    hyperparameters = {
        'n_estimators': args.n_estimators,
        'max_depth': args.max_depth,
        'min_samples_leaf': args.min_samples_leaf,
        'min_samples_split': args.min_samples_split,
        'max_features': args.max_features,
        'C': args.C,
        'max_iter': args.max_iter,
        'solver': args.solver,
        'criterion': args.criterion
    }

    # Train model
    print(f"Training {args.model_type} model...")
    model = train_model(args.model_type, hyperparameters, X_train, y_train)

    # Save model and preprocessor
    try:
        print("Saving model artifacts...")
        
        # Save model
        model_path = os.path.join(args.model_dir, 'model.joblib')
        joblib.dump(model, model_path)
        print(f"Model saved to: {model_path}")

        # Copy preprocessor to model directory (IMPORTANT!)
        if args.preprocessor and os.path.exists(args.preprocessor):
            preprocessor_source = os.path.join(args.preprocessor, 'preprocessor.joblib')
            if os.path.exists(preprocessor_source):
                import shutil
                preprocessor_dest = os.path.join(args.model_dir, 'preprocessor.joblib')
                shutil.copy(preprocessor_source, preprocessor_dest)
                print(f"Preprocessor copied to: {preprocessor_dest}")
            else:
                print(f"Warning: Preprocessor not found at {preprocessor_source}")
        else:
            print("Warning: No preprocessor channel provided")

        # Save model metadata
        model_info = {
            'model_type': args.model_type,
            'hyperparameters': hyperparameters,
            'feature_count': X_train.shape[1],
            'training_samples': X_train.shape[0]
        }

        with open(os.path.join(args.model_dir, 'model_info.json'), 'w') as f:
            json.dump(model_info, f, indent=2)

        print(f"Model artifacts saved to: {args.model_dir}")
        print(f"Contents: {os.listdir(args.model_dir)}")

    except Exception as e:
        print(f"Error saving model: {str(e)}")
        import traceback
        traceback.print_exc()
        raise

    print("Training completed successfully!")