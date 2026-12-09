"""
Model evaluation script for SageMaker Pipeline
Adapted from AWS sample to work with custom sklearn models
"""

import os
import sys
import json
import joblib
import argparse
import tarfile
import pandas as pd

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

def is_safe_path(path, base_path):
    """
    Validate that extracted path doesn't escape base directory
    Prevents CWE-22 path traversal attacks
    """
    # Resolve to absolute path and check it starts with base_path
    abs_base = os.path.abspath(base_path)
    abs_path = os.path.abspath(os.path.join(base_path, path))
    return abs_path.startswith(abs_base)

def safe_extract_tar(tar_path, extract_path):
    """
    Safely extract tar file with path traversal protection
    """
    with tarfile.open(tar_path, 'r:gz') as tar:
        # Validate all members before extraction
        for member in tar.getmembers():
            if not is_safe_path(member.name, extract_path):
                raise ValueError(f"Attempted path traversal in tar file: {member.name}")

        # Extract safely - use filter parameter for Python 3.12+, else validate manually
        # We already validated above, so this is safe
        if hasattr(tarfile, 'data_filter'):
            # Python 3.12+ - use data filter
            tar.extractall(path=extract_path, filter='data')  # nosec B202 - Safe: all members validated via is_safe_path() before extraction
        else:
            # Older Python - manual validation (already done above)
            tar.extractall(path=extract_path)  # nosec B202 - Safe: all members validated via is_safe_path() at line 35-37

def evaluate_model(model_path, test_data_path, output_path):
    """
    Evaluate the trained model on test data and generate evaluation report
    """

    # Extract model from tar.gz if needed
    model_dir = os.path.dirname(model_path)
    model_tar_path = os.path.join(model_dir, 'model.tar.gz')

    print(f"Model directory: {model_dir}")
    print(f"Files in model directory: {os.listdir(model_dir)}")

    if os.path.exists(model_tar_path) and not os.path.exists(model_path):
        print(f"Extracting model from {model_tar_path}...")
        safe_extract_tar(model_tar_path, model_dir)
        print(f"Extraction complete. Files now: {os.listdir(model_dir)}")
    
    # Verify model file exists
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    print(f"Loading test data from: {test_data_path}")
    test_df = pd.read_csv(test_data_path, header=None)  # No header in SageMaker format
    y_test = test_df.iloc[:, 0].values  # Target
    X_test = test_df.iloc[:, 1:].values  # Features
    print(f"Test data shape: {test_df.shape}")

    print(f"Loading model from: {model_path}")
    model = joblib.load(model_path)
    print("Making predictions...")
    y_pred = model.predict(X_test)

    # Get prediction probabilities if available
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X_test)
        print(f"Prediction probabilities shape: {y_pred_proba.shape}")
    else:
        y_pred_proba = None
        print("Model does not support probability predictions")

    # Calculate metrics
    print("Calculating evaluation metrics...")
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    # Calculate AUC for binary classification
    auc_score = 0.0
    if y_pred_proba is not None:
        try:
            if y_pred_proba.shape[1] == 2:  # Binary classification
                auc_score = roc_auc_score(y_test, y_pred_proba[:, 1])
            else:  # Multi-class
                auc_score = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='weighted')
        except Exception as e:
            print(f"Could not calculate AUC score: {e}")
            auc_score = 0.0

    # Generate confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Generate classification report
    class_report = classification_report(y_test, y_pred, output_dict=True)

    # Create comprehensive evaluation results
    evaluation_result = {
        "classification_metrics": {
            "accuracy": {"value": float(accuracy)},
            "precision": {"value": float(precision)},
            "recall": {"value": float(recall)},
            "f1_score": {"value": float(f1)},
            "auc_score": {"value": float(auc_score)}
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": class_report,
        "test_samples": int(len(y_test)),
        "feature_count": int(X_test.shape[1])
    }

    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Test Samples: {len(y_test)}")
    print(f"Features: {X_test.shape[1]}")
    print(f"\nMetrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  AUC Score: {auc_score:.4f}")
    print(f"\nConfusion Matrix:")
    print(cm)

    # Save evaluation results
    os.makedirs(output_path, exist_ok = True)

    # Save main evaluation report
    evaluation_path = os.path.join(output_path, "evaluation.json")
    with open(evaluation_path, 'w') as f:
        json.dump(evaluation_result, f, indent = 2)

    # Save individual metric files for SageMaker Pipeline property files
    metrics_dir = os.path.join(output_path, "metrics")
    os.makedirs(metrics_dir, exist_ok = True)

    # Save each metric as a separate JSON file
    for metric_name, metric_data in evaluation_result["classification_metrics"].items():
        metric_file = os.path.join(metrics_dir, f"{metric_name}.json")
        with open(metric_file, 'w') as f:
            json.dump(metric_data, f)

    # Create a property file for SageMaker Pipeline (this is important!)
    property_dict = {
        "classification_metrics": {
            "accuracy": {"value": float(accuracy)},
            "precision": {"value": float(precision)},
            "recall": {"value": float(recall)},
            "f1_score": {"value": float(f1)},
            "auc_score": {"value": float(auc_score)}
        }
    }

    # This is the key file that SageMaker Pipeline will read
    evaluation_properties_path = os.path.join(output_path, "evaluation_properties.json")
    with open(evaluation_properties_path, 'w') as f:
        json.dump(property_dict, f, indent=2)

    print(f"\nEvaluation results saved to: {output_path}")
    print(f"Files created: {os.listdir(output_path)}")

    return evaluation_result

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type = str, required = True, help = 'Path to the trained model')
    parser.add_argument('--test-data-path', type = str, required = True, help = 'Path to test data')
    parser.add_argument('--output-path', type = str, required = True, help = 'Path to save evaluation results')

    args = parser.parse_args()

    try:
        evaluation_result = evaluate_model(
            model_path = args.model_path,
            test_data_path = args.test_data_path,
            output_path = args.output_path
        )

        print("Evaluation completed successfully!")

        # Print key metric for pipeline decision making
        auc_score = evaluation_result["classification_metrics"]["auc_score"]["value"]
        print(f"\nKey Metric - AUC Score: {auc_score:.4f}")

    except Exception as e:
        print(f"Evaluation failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)