"""
Lambda function to trigger pipeline retraining on drift detection
"""
import json
import boto3
import os

def lambda_handler(event, context):
    """
    Triggered by CloudWatch alarm when drift detected
    Starts the retraining pipeline
    """

    # Initialize clients
    sagemaker_client = boto3.client('sagemaker')
    sns_client = boto3.client('sns')

    # Get environment variables
    pipeline_name = os.environ.get('PIPELINE_NAME', 'bank-credit-scoring-train-prod')
    retrain_data_uri = os.environ.get('RETRAIN_DATA_URI', '')
    sns_topic_arn = os.environ.get('SNS_TOPIC_ARN', '')

    print(f"Drift detected! Event: {json.dumps(event)}")
    print(f"Pipeline: {pipeline_name}")
    print(f"Retrain data: {retrain_data_uri}")

    try:
        # Prepare pipeline parameters
        pipeline_parameters = [
            {
                'Name': 'ModelApprovalStatus',
                'Value': 'PendingManualApproval'
            }
        ]

        # Add retrain data URI if provided
        if retrain_data_uri:
            pipeline_parameters.append({
                'Name': 'InputDataUrl',
                'Value': retrain_data_uri
            })

        # Start pipeline execution
        response = sagemaker_client.start_pipeline_execution(
            PipelineName = pipeline_name,
            PipelineExecutionDisplayName = f'drift-triggered-{context.request_id}',
            PipelineParameters = pipeline_parameters
        )

        execution_arn = response['PipelineExecutionArn']
        print(f"Pipeline execution started: {execution_arn}")

        # Send SNS notification
        if sns_topic_arn:
            message = f"""
Data Drift Detected - Retraining Pipeline Triggered

Pipeline: {pipeline_name}
Execution ARN: {execution_arn}
Retrain Data: {retrain_data_uri or 'Using default'}
Trigger: CloudWatch Alarm - Model Monitoring

The model retraining pipeline has been automatically started due to detected data drift.
Please monitor the execution in the SageMaker console.
            """

            sns_client.publish(
                TopicArn = sns_topic_arn,
                Subject = 'Model Retraining Triggered - Data Drift',
                Message = message
            )

        return {
            'statusCode': 200,
            'body': json.dumps({
                'message': 'Pipeline execution started',
                'execution_arn': execution_arn,
                'pipeline_name': pipeline_name
            })
        }

    except Exception as e:
        error_msg = f"Error starting pipeline: {str(e)}"
        print(error_msg)

        # Send error notification
        if sns_topic_arn:
            sns_client.publish(
                TopicArn = sns_topic_arn,
                Subject = 'ERROR: Failed to Trigger Retraining',
                Message = error_msg
            )

        return {
            'statusCode': 500,
            'body': json.dumps({'error': str(e)})
        }