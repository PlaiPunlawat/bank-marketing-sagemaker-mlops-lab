"""
Inference script for custom sklearn models
Compatible with SageMaker real-time endpoints
Adapted from train_&_deploy_ml.ipynb
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from io import StringIO

# Import sklearn components
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, OrdinalEncoder, StandardScaler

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

def model_fn(model_dir):
    """
    Load the model and preprocessor for inference
    This function is called once when the endpoint starts
    """
    print(f"Loading model from: {model_dir}")
    # Load model
    model_path = os.path.join(model_dir, "model.joblib")
    model = joblib.load(model_path)
    print(f"Model loaded successfully: {type(model)}")

    # Load preprocessor if it exists (for pipeline-trained models)
    preprocessor = None
    preprocessor_path = os.path.join(model_dir, "preprocessor.joblib")
    if os.path.exists(preprocessor_path):
        preprocessor = Data_Preprocessor.load_preprocessor(preprocessor_path)
        print("Preprocessor loaded successfully")
    else:
        print("Warning: No preprocessor found. Expecting preprocessed input.")

    # Load model info if available
    model_info_path = os.path.join(model_dir, "model_info.json")
    model_info = {}
    if os.path.exists(model_info_path):
        with open(model_info_path, 'r') as f:
            model_info = json.load(f)
        print(f"Model info loaded: {model_info.get('model_type', 'unknown')}")

    return {
        'model': model,
        'preprocessor': preprocessor,
        'model_info': model_info
    }

def validate_input_data(df):
    """
    Validate input data for inference
    Returns: (is_valid, error_message)
    """
    # Expected features for bank marketing dataset
    expected_features = [
        'age', 'job', 'marital', 'education', 'default',
        'balance', 'housing', 'loan', 'contact', 'duration',
        'campaign', 'pdays', 'previous', 'month', 'poutcome'
    ]

    # Check for empty dataframe
    if df.empty:
        return False, "Input data is empty"

    # Check for missing required columns (warn but don't fail - preprocessor will handle)
    missing_cols = [col for col in expected_features if col not in df.columns]
    if missing_cols:
        print(f"Warning: Missing columns (will use defaults): {missing_cols}")

    # Validate numerical ranges
    if 'age' in df.columns:
        invalid_age = df[(df['age'] < 18) | (df['age'] > 120)]
        if not invalid_age.empty:
            print(f"Warning: {len(invalid_age)} records with invalid age values")

    if 'balance' in df.columns:
        # Balance can be negative (overdraft) but check for extreme values
        extreme_balance = df[(df['balance'] < -100000) | (df['balance'] > 1000000)]
        if not extreme_balance.empty:
            print(f"Warning: {len(extreme_balance)} records with extreme balance values")

    if 'duration' in df.columns:
        invalid_duration = df[df['duration'] < 0]
        if not invalid_duration.empty:
            return False, f"Invalid duration values: must be >= 0"

    if 'campaign' in df.columns:
        invalid_campaign = df[(df['campaign'] < 1) | (df['campaign'] > 100)]
        if not invalid_campaign.empty:
            print(f"Warning: {len(invalid_campaign)} records with unusual campaign values")

    # Check for null values
    null_cols = df.columns[df.isnull().any()].tolist()
    if null_cols:
        print(f"Warning: Null values found in columns: {null_cols}")

    return True, "Validation passed"

def input_fn(request_body, content_type = 'application/json'):
    """
    Parse and validate input data for inference
    """
    print(f"Processing input with content_type: {content_type}")

    try:
        if content_type == 'application/json':
            # Convert bytes to string if needed
            if isinstance(request_body, bytes):
                request_body = request_body.decode('utf-8')

            # Parse JSON
            try:
                data = json.loads(request_body)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON format: {str(e)}")

            # Handle different input formats
            if 'instances' in data:
                # Multi-instance format: {"instances": [{"age": 25, ...}, {...}]}
                df = pd.DataFrame(data['instances'])
            elif isinstance(data, list):
                # Direct list format: [{"age": 25, ...}, {...}]
                df = pd.DataFrame(data)
            else:
                # Single instance format: {"age": 25, ...}
                df = pd.DataFrame([data])

            print(f"Input data shape: {df.shape}")
            print(f"Input columns: {list(df.columns)}")

        elif content_type == 'text/csv':
            # Handle CSV input
            if isinstance(request_body, bytes):
                request_body = request_body.decode('utf-8')

            try:
                df = pd.read_csv(StringIO(request_body))
                print(f"CSV input data shape: {df.shape}")
            except Exception as e:
                raise ValueError(f"Invalid CSV format: {str(e)}")

        else:
            raise ValueError(f"Unsupported content type: {content_type}")

        # Validate input data
        is_valid, message = validate_input_data(df)
        if not is_valid:
            raise ValueError(f"Input validation failed: {message}")

        print(f"Input validation: {message}")
        return df

    except Exception as e:
        print(f"Error in input_fn: {str(e)}")
        raise

def predict_fn(input_data, model_dict):
    """
    Make predictions on the input data
    """
    model = model_dict['model']
    preprocessor = model_dict['preprocessor']
    model_info = model_dict.get('model_info', {})

    print(f"Making predictions on data shape: {input_data.shape}")

    # Apply preprocessing if preprocessor is available
    if preprocessor:
        print("Applying preprocessing...")
        X_processed, _ = preprocessor.transform(input_data)
        print(f"Processed data shape: {X_processed.shape}")
    else:
        # Assume data is already preprocessed
        print("Using input data directly (assuming preprocessed)")
        X_processed = input_data.values if isinstance(input_data, pd.DataFrame) else input_data

    # Make predictions
    predictions = model.predict(X_processed)
    print(f"Predictions shape: {predictions.shape}")

    # Get prediction probabilities if available
    probabilities = None
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(X_processed)
        print(f"Probabilities shape: {probabilities.shape}")

    # Decode predictions if we have label encoder
    decoded_predictions = predictions
    if preprocessor and hasattr(preprocessor, 'encoders') and 'y' in preprocessor.encoders:
        encoder = preprocessor.encoders['y']
        decoded_predictions = encoder.inverse_transform(predictions)
        print("Predictions decoded using label encoder")

    # Format results
    result = {
        'predictions': decoded_predictions.tolist(),
        'model_type': model_info.get('model_type', 'unknown')
    }

    # Add probabilities if available
    if probabilities is not None:
        result['probabilities'] = probabilities.tolist()
        # Add confidence (max probability)
        result['confidence'] = np.max(probabilities, axis=1).tolist()

    return result

def output_fn(prediction_output, accept = 'application/json'):
    """
    Format the prediction output
    """
    print(f"Formatting output with accept type: {accept}")

    if accept == 'application/json':
        return json.dumps(prediction_output)
    elif accept == 'text/csv':
        # Convert to CSV format
        predictions = prediction_output.get('predictions', [])
        probabilities = prediction_output.get('probabilities', [])

        if probabilities:
            df = pd.DataFrame({
                'prediction': predictions,
                'probability_class_0': [p[0] for p in probabilities],
                'probability_class_1': [p[1] for p in probabilities] if len(probabilities[0]) > 1 else [0] * len(probabilities)
            })
        else:
            df = pd.DataFrame({'prediction': predictions})

        return df.to_csv(index=False)
    else:
        raise ValueError(f"Unsupported accept type: {accept}")

# Health check endpoint
def ping():
    """
    Health check function
    """
    return {'status': 'healthy'}

if __name__ == "__main__":
    # Test the inference script locally
    print("Testing inference script locally...")

    # Create a sample input
    test_input = {
        "instances": [
            {
                "age": 30,
                "job": "admin.",
                "marital": "married",
                "education": "tertiary",
                "default": "no",
                "balance": 1500,
                "housing": "yes",
                "loan": "no",
                "contact": "cellular",
                "day": 15,
                "month": "may",
                "duration": 250,
                "campaign": 2,
                "pdays": -1,
                "previous": 0,
                "poutcome": "unknown"
            }
        ]
    }

    print(f"Test input: {test_input}")
    df = input_fn(json.dumps(test_input))
    print(f"Parsed input shape: {df.shape}")
    print(f"Parsed input:\n{df}")