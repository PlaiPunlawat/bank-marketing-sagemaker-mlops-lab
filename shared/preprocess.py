"""
Custom preprocessing step for bank marketing data using your Data_Preprocessor class
Adapted from train_&_deploy_ml.ipynb for SageMaker Pipeline integration
"""

import os
import sys
import pandas as pd
import numpy as np
import json
import argparse
import joblib

from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import (
    OneHotEncoder,
    LabelEncoder,
    OrdinalEncoder,
    StandardScaler
)
from sklearn.model_selection import train_test_split

class Data_Preprocessor:
    """Custom Bank data Preprocessing Class"""

    def __init__(self):
        self.encoders = {}
        self.scaler = StandardScaler()
        self.feature_names = None

    def fit_transform(self, X_train, y_train):
        X_processed = X_train.copy()
        y_processed = y_train.copy()

        # Define feature categories
        ohe_features = ['job', 'marital', 'contact', 'month', 'poutcome', 'housing', 'loan', 'default']
        oe_features = ['education']
        ss_features = ['age', 'balance', 'duration', 'campaign', 'pdays', 'previous']

        # OneHot Encoding
        for feature in ohe_features:
            if feature in X_processed.columns:
                encoder = OneHotEncoder(
                    drop = 'first',
                    sparse_output = False,
                    handle_unknown = 'ignore'
                )
                encoded = encoder.fit_transform(X_processed[[feature]])
                feature_names = encoder.get_feature_names_out([feature])

                for i, name in enumerate(feature_names):
                    X_processed[name] = encoded[:, i]

                X_processed.drop(columns = [feature], inplace = True)
                self.encoders[feature] = encoder

        # Ordinal Encoding for education
        for feature in oe_features:
            if feature in X_processed.columns:
                encoder = OrdinalEncoder(
                    categories = [['unknown', 'primary', 'secondary', 'tertiary']],
                    dtype = int,
                    handle_unknown = 'use_encoded_value',
                    unknown_value = -1
                )
                encoded = encoder.fit_transform(X_processed[[feature]])
                X_processed[feature] = encoded.flatten()
                self.encoders[feature] = encoder

        # Scale numerical features
        available_numerical = [col for col in ss_features if col in X_processed.columns]
        if available_numerical:
            X_processed[available_numerical] = self.scaler.fit_transform(X_processed[available_numerical])

        # Encode target
        encoder = LabelEncoder()
        y_processed = encoder.fit_transform(y_processed.astype(str))
        self.encoders['y'] = encoder

        # Store feature names for consistent ordering
        self.feature_names = list(X_processed.columns)

        return X_processed, y_processed

    def transform(self, X_test, y_test = None):
        X_processed = X_test.copy()

        # Apply same transformations as training
        ohe_features = ['job', 'marital', 'contact', 'month', 'poutcome', 'housing', 'loan', 'default']
        oe_features = ['education']
        ss_features = ['age', 'balance', 'duration', 'campaign', 'pdays', 'previous']

        # OneHot encoding
        for feature in ohe_features:
            if feature in X_processed.columns and feature in self.encoders:
                encoder = self.encoders[feature]
                encoded = encoder.transform(X_processed[[feature]])
                feature_names = encoder.get_feature_names_out([feature])

                for i, name in enumerate(feature_names):
                    X_processed[name] = encoded[:, i]
                X_processed.drop(columns = [feature], inplace = True)

        # Ordinal encoding
        for feature in oe_features:
            if feature in X_processed.columns and feature in self.encoders:
                encoder = self.encoders[feature]
                encoded = encoder.transform(X_processed[[feature]])
                X_processed[feature] = encoded.flatten()

        # Scale numerical features
        available_numerical = [col for col in ss_features if col in X_processed.columns]
        if available_numerical:
            X_processed[available_numerical] = self.scaler.transform(X_processed[available_numerical])

        # Ensure same columns
        if self.feature_names:
            for col in self.feature_names:
                if col not in X_processed.columns:
                    X_processed[col] = 0
            X_processed = X_processed[self.feature_names]

        # Transform target if provided
        y_processed = None
        if y_test is not None and 'y' in self.encoders:
            y_processed = self.encoders['y'].transform(y_test.astype(str))
        return X_processed, y_processed

    def save_preprocessor(self, path):
        """Save the fitted preprocessor components"""
        preprocessor_data = {
            'encoders': self.encoders,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        joblib.dump(preprocessor_data, path)
        print(f"Preprocessor components saved to {path}")

    @classmethod
    def load_preprocessor(cls, path):
        """Load a fitted preprocessor from saved components"""
        preprocessor_data = joblib.load(path)
        preprocessor = cls()
        preprocessor.encoders = preprocessor_data['encoders']
        preprocessor.scaler = preprocessor_data['scaler']
        preprocessor.feature_names = preprocessor_data['feature_names']
        return preprocessor

def preprocess_data(input_data_path, output_path, use_smote = True):
    """Main preprocessing function adapted for SageMaker Pipeline"""

    try:
        print(f"START PREPROCESSING")

        # Check if input_data_path is a file or directory
        if os.path.isfile(input_data_path):
            # Direct file path provided
            csv_file_path = input_data_path
            print(f"Using specified file: {csv_file_path}")
        elif os.path.isdir(input_data_path):
            # Directory provided - find CSV file
            import glob
            csv_files = glob.glob(os.path.join(input_data_path, "*.csv"))
            if not csv_files:
                raise FileNotFoundError(f"No CSV files found in directory: {input_data_path}")
            csv_file_path = csv_files[0]
            print(f"Auto-detected CSV file: {csv_file_path}")
        else:
            raise FileNotFoundError(f"Input path not found: {input_data_path}")

        # Check if input file exists
        if not os.path.exists(csv_file_path):
            raise FileNotFoundError(f"Input data file not found: {csv_file_path}")

        # Load data
        try:
            # Semicolon separator
            df = pd.read_csv(csv_file_path, sep = ';')
            print(f"Target distribution:\n{df['y'].value_counts()}")
            print(f"Successfully loaded data with semicolon separator.")
        except Exception as e1:
            print(f"Failed with semicolon separator: {e1}")
            try:
                # Fallback to comma separator
                df = pd.read_csv(csv_file_path, sep = ',')
                print(f"Target distribution:\n{df['y'].value_counts()}")
                print(f"Successfully loaded data with comma separator.")
            except Exception as e2:
                print(f"Failed with comma separator: {e2}")
                raise ValueError(f"Failed to read CSV file with both separators. Semicolon error: {e1}, Comma error: {e2}")

        print(f"Data shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")

        # Split the data
        X = df.drop('y', axis = 1)
        y = df['y']
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size = 0.25, shuffle = True,
            stratify = y, random_state = 42
            )
        print(f"Train shape: {X_train.shape}")
        print(f"Test shape: {X_test.shape}")

        # Initialize and fit preprocessor
        print("Initializing preprocessor...")
        try:
            preprocessor = Data_Preprocessor()
            print("Preprocessor initialized successfully")
            print("Starting fit_transform...")
            X_train_processed, y_train_processed = preprocessor.fit_transform(X_train, y_train)
            print("fit_transform completed successfully")
        except Exception as e:
            print(f"ERROR in preprocessor fit_transform: {str(e)}")
            import traceback
            traceback.print_exc()
            raise e
        print(f"Processed train shape: {X_train_processed.shape}")
        print(f"Processed train target shape: {y_train_processed.shape}")

        # Apply SMOTE if requested
        if use_smote:
            print("Applying SMOTE for class balance...")
            try:
                smote = SMOTE(random_state = 42)
                X_train_processed, y_train_processed = smote.fit_resample(X_train_processed, y_train_processed)

                print(f"SMOTE - Train shape: {X_train_processed.shape}")
                print(f"SMOTE - Train target distribution: {np.bincount(y_train_processed)}")
            except Exception as e:
                print(f"ERROR in SMOTE: {str(e)}")
                print("Continuing without SMOTE...")
                import traceback
                traceback.print_exc()

        # Transform test sets
        X_test_processed, y_test_processed = preprocessor.transform(X_test, y_test)
        print(f"Transformed test shape: {X_test_processed.shape}")

        # Create output directories
        print(f"Creating output directory: {output_path}")
        try:
            os.makedirs(output_path, exist_ok = True)
            print(f"Main output directory created successfully: {output_path}")
            # Create specific subdirectories as expected by SageMaker
            subdirs = ['train', 'test']
            for subdir in subdirs:
                subdir_path = os.path.join(output_path, subdir)
                os.makedirs(subdir_path, exist_ok = True)
                print(f"Created subdirectory: {subdir_path}")

            print("All output directories created successfully")
        except Exception as e:
            print(f"ERROR creating output directories: {str(e)}")
            import traceback
            traceback.print_exc()
            raise e

        # Save processed datasets in SageMaker expected format
        print("Saving processed datasets...")
        try:
            # Save training data (target first, no headers for SageMaker)
            train_df = pd.DataFrame(X_train_processed, columns = preprocessor.feature_names)
            train_df.insert(0, 'y', y_train_processed)
            train_path = os.path.join(output_path, 'train', 'train.csv')
            train_df.to_csv(train_path, index=False, header=False)
            print(f"SAVED train data to: {train_path} (shape: {train_df.shape})")

            # Save test data
            test_df = pd.DataFrame(X_test_processed, columns = preprocessor.feature_names)
            test_df.insert(0, 'y', y_test_processed)
            test_path = os.path.join(output_path, 'test', 'test.csv')
            test_df.to_csv(test_path, index = False, header = False)
            print(f"SAVED test data to: {test_path} (shape: {test_df.shape})")

            # Save preprocessor
            preprocessor_dir = os.path.join(output_path, 'preprocessor')
            os.makedirs(preprocessor_dir, exist_ok=True)
            preprocessor_path = os.path.join(preprocessor_dir, 'preprocessor.joblib')
            preprocessor.save_preprocessor(preprocessor_path)
            print(f"SAVED preprocessor to: {preprocessor_path}")

            # Save metadata
            metadata = {
                'feature_names': preprocessor.feature_names,
                'train_shape': list(X_train_processed.shape),
                'test_shape': list(X_test_processed.shape),
                'use_smote': use_smote,
                'target_classes': list(preprocessor.encoders['y'].classes_) if 'y' in preprocessor.encoders else []
            }
            metadata_path = os.path.join(output_path, 'metadata.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent = 2)
            print(f"SAVED metadata to: {metadata_path}")

        except Exception as e:
            print(f"ERROR saving files: {str(e)}")
            import traceback
            traceback.print_exc()
            raise e

        print("=== PREPROCESSING SUMMARY ===")
        print(f"SUCCESS - Original data shape: {df.shape}")
        print(f"SUCCESS - Train shape: {X_train_processed.shape}")
        print(f"SUCCESS - Test shape: {X_test_processed.shape}")
        print(f"SUCCESS - SMOTE applied: {use_smote}")
        print(f"SUCCESS - All files saved to: {output_path}")
        print("PREPROCESSING COMPLETED SUCCESSFULLY")

        return {
            'train_data': train_path,
            'test_data': test_path,
            'preprocessor': preprocessor_path,
            'metadata': metadata_path
        }

    except Exception as e:
        print(f"ERROR: Preprocessing failed: {str(e)}")
        print(f"Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        raise e

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-data', type = str, required = True)
    parser.add_argument('--output-dir', type = str, required = True)
    parser.add_argument('--use-smote', type = str, default = 'true')

    args = parser.parse_args()

    print(f"Parsed arguments:")
    print(f"  input-data: {args.input_data}")
    print(f"  output-dir: {args.output_dir}")
    print(f"  use-smote: {args.use_smote}")

    use_smote = args.use_smote.lower() == 'true'

    print("Starting preprocessing...")
    result = preprocess_data(
        input_data_path = args.input_data,
        output_path = args.output_dir,
        use_smote = use_smote
    )
    print(f"Result: {result}")