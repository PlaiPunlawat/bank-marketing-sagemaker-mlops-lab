"""
Model registration script for SageMaker Model Registry
Adapted to work with custom sklearn models
"""

import os
import json
import boto3
import argparse
import sys

def register_model(
    model_package_group_name,
    training_job_name,
    model_approval_status,
    evaluation_results_path,
    model_artifacts_s3_uri,
    inference_image_uri,
    output_path,
    region
):
    """
    Register the trained model to SageMaker Model Registry
    """

    # Initialize SageMaker client
    sm_client = boto3.client("sagemaker", region_name = region)

    print(f"Registering model from training job: {training_job_name}")
    print(f"Model package group: {model_package_group_name}")
    print(f"Model artifacts S3 URI: {model_artifacts_s3_uri}")

    # Load evaluation results
    evaluation_path = os.path.join(evaluation_results_path, "evaluation.json")
    try:
        with open(evaluation_path, 'r') as f:
            evaluation_data = json.load(f)
        print(f"Loaded evaluation results from: {evaluation_path}")
    except Exception as e:
        print(f"Warning: Could not load evaluation results: {e}")
        evaluation_data = {}

    # Get training job details
    try:
        training_job_details = sm_client.describe_training_job(TrainingJobName = training_job_name)
        print(f"Retrieved training job details for: {training_job_name}")
    except Exception as e:
        print(f"Error retrieving training job details: {e}")
        sys.exit(1)

    # Prepare model metrics for registration
    model_metrics = None
    if evaluation_data.get("classification_metrics"):
        metrics_data = evaluation_data["classification_metrics"]

        # Format metrics for SageMaker Model Registry
        model_metrics = {
            "ModelQuality": {
                "Statistics": {
                    "ContentType": "application/json",
                    "S3Uri": f"{model_artifacts_s3_uri.replace('/model.tar.gz', '')}/evaluation.json"
                }
            }
        }

        print("Model metrics prepared for registration")

    # Create inference specification
    inference_specification = {
        "Containers": [
            {
                "Image": inference_image_uri,
                "ModelDataUrl": model_artifacts_s3_uri,
                "Framework": "SKLEARN",
                "FrameworkVersion": "1.0-1"
            }
        ],
        "SupportedContentTypes": ["application/json", "text/csv"],
        "SupportedResponseMIMETypes": ["application/json", "text/csv"]
    }

    # Prepare model package description
    key_metrics = evaluation_data.get("classification_metrics", {})
    auc_score = key_metrics.get("auc_score", {}).get("value", 0.0)
    accuracy = key_metrics.get("accuracy", {}).get("value", 0.0)

    model_description = f"Custom sklearn model trained on bank marketing data. " \
                       f"AUC Score: {auc_score:.4f}, Accuracy: {accuracy:.4f}. " \
                       f"Training job: {training_job_name}"

    # Create model package
    try:
        print("Creating model package...")

        create_model_package_input = {
            "ModelPackageGroupName": model_package_group_name,
            "ModelPackageDescription": model_description,
            "ModelApprovalStatus": model_approval_status,
            "InferenceSpecification": inference_specification
        }

        # Add model metrics if available
        if model_metrics:
            create_model_package_input["ModelMetrics"] = model_metrics

        # Create the model package
        response = sm_client.create_model_package(**create_model_package_input)

        model_package_arn = response["ModelPackageArn"]
        print(f"✅ Model package created successfully!")
        print(f"Model Package ARN: {model_package_arn}")

        # Save registration results
        os.makedirs(output_path, exist_ok=True)

        registration_result = {
            "model_package_arn": model_package_arn,
            "model_package_group_name": model_package_group_name,
            "training_job_name": training_job_name,
            "model_approval_status": model_approval_status,
            "model_artifacts_s3_uri": model_artifacts_s3_uri,
            "model_description": model_description,
            "evaluation_metrics": evaluation_data.get("classification_metrics", {}),
            "registration_timestamp": response.get("CreationTime", "").isoformat() if response.get("CreationTime") else ""
        }

        # Save registration result
        result_path = os.path.join(output_path, "registration_result.json")
        with open(result_path, 'w') as f:
            json.dump(registration_result, f, indent=2, default=str)

        print(f"Registration results saved to: {result_path}")

        return registration_result

    except Exception as e:
        print(f"❌ Error creating model package: {str(e)}")
        sys.exit(1)

def ensure_model_package_group_exists(model_package_group_name, sm_client):
    """
    Ensure the model package group exists, create if it doesn't
    """
    try:
        sm_client.describe_model_package_group(ModelPackageGroupName=model_package_group_name)
        print(f"Model package group '{model_package_group_name}' already exists")
    except sm_client.exceptions.ClientError as e:
        if e.response['Error']['Code'] == 'ValidationException':
            print(f"Creating model package group: {model_package_group_name}")
            sm_client.create_model_package_group(
                ModelPackageGroupName=model_package_group_name,
                ModelPackageGroupDescription=f"Model package group for custom bank marketing models - {model_package_group_name}"
            )
            print(f"✅ Model package group created: {model_package_group_name}")
        else:
            raise

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-package-group-name', type = str, required = True)
    parser.add_argument('--training-job-name', type = str, required = True)
    parser.add_argument('--model-approval-status', type = str, default = 'PendingManualApproval')
    parser.add_argument('--evaluation-results-path', type = str, required = True)
    parser.add_argument('--model-artifacts-s3-uri', type = str, required = True)
    parser.add_argument('--inference-image-uri', type = str, required = True)
    parser.add_argument('--output-path', type = str, required = True)
    parser.add_argument('--region', type = str, required = True)

    args = parser.parse_args()

    print("Starting model registration process...")
    print(f"Arguments: {vars(args)}")

    # Initialize SageMaker client
    sm_client = boto3.client("sagemaker", region_name = args.region)

    # Ensure model package group exists
    ensure_model_package_group_exists(args.model_package_group_name, sm_client)

    # Register the model
    try:
        result = register_model(
            model_package_group_name = args.model_package_group_name,
            training_job_name = args.training_job_name,
            model_approval_status = args.model_approval_status,
            evaluation_results_path = args.evaluation_results_path,
            model_artifacts_s3_uri = args.model_artifacts_s3_uri,
            inference_image_uri = args.inference_image_uri,
            output_path = args.output_path,
            region = args.region
        )

        print("Model registration completed successfully!")
        print(f"Model Package ARN: {result['model_package_arn']}")

    except Exception as e:
        print(f"❌ Model registration failed: {str(e)}")
        sys.exit(1)