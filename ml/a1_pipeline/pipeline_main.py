"""
Main MLOps Pipeline for Bank Credit Scoring Classification
Converted from test_1.ipynb to reusable Python script
"""

import boto3
import sagemaker

from sagemaker.inputs import TrainingInput

from sagemaker.processing import (
    ProcessingInput,
    ProcessingOutput
)

from sagemaker.sklearn.processing import SKLearnProcessor
from sagemaker.sklearn.estimator import SKLearn

from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.steps import (
    ProcessingStep,
    TrainingStep,
    CacheConfig
)
from sagemaker.workflow.parameters import (
    ParameterFloat,
    ParameterString
)
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.conditions import ConditionGreaterThanOrEqualTo
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.pipeline_definition_config import PipelineDefinitionConfig


def create_pipeline(
    region = 'us-east-1',
    role = None,
    bucket_name = None,
    input_s3_url = None,
    pipeline_name = "bank-credit-scoring-train-prod",
    bucket_prefix = "bank-credit-scoring",
    model_package_group_name = 'bank-credit-scoring-model-group',
    process_instance_type = "ml.m5.large",
    train_instance_type = "ml.m5.xlarge",
    model_type = "random-forest",
    test_score_threshold = 0.75
):
    """
    Create SageMaker MLOps Pipeline for Bank Credit Scoring
    Args:
        region: AWS region
        role: SageMaker execution role ARN
        bucket_name: S3 bucket name
        input_s3_url: S3 URL to input data
        pipeline_name: Name of the pipeline
        bucket_prefix: S3 prefix for pipeline outputs
        model_package_group_name: Model registry group name
        process_instance_type: Instance type for processing jobs
        train_instance_type: Instance type for training jobs
        model_type: Type of model (random-forest, logistic-regression, decision-tree)
        test_score_threshold: Minimum AUC score for model registration
        enable_baseline_monitoring: Whether to enable baseline monitoring step
    Returns:
        Pipeline object
    """

    print(f"Creating pipeline: {pipeline_name}")

    # S3 URIs
    output_s3_prefix = f"s3://{bucket_name}/{bucket_prefix}"

    # Pipeline outputs
    output_s3_url = f"{output_s3_prefix}/output"

    print(f"Output S3 prefix: {output_s3_prefix}")
    print(f"Pipeline outputs: {output_s3_url}")

    # Create pipeline session
    boto_session = boto3.Session(region_name = region)
    sagemaker_client = boto_session.client("sagemaker")
    pipeline_session = PipelineSession(
        boto_session = boto_session,
        sagemaker_client = sagemaker_client,
        default_bucket = bucket_name,
    )

    # Cache configuration
    cache_config = CacheConfig(
        enable_caching = True,
        expire_after = "P30d"
    )

    # Pipeline parameters
    input_s3_url_param = ParameterString(
        name = "InputDataUrl",
        default_value = input_s3_url
    )
    process_instance_type_param = ParameterString(
        name = "ProcessingInstanceType",
        default_value = process_instance_type
    )
    train_instance_type_param = ParameterString(
        name = "TrainingInstanceType",
        default_value = train_instance_type
    )
    model_type_param = ParameterString(
        name = "ModelType",
        default_value = model_type
    )
    test_score_threshold_param = ParameterFloat(
        name="TestScoreThreshold",
        default_value = test_score_threshold
    )
    model_package_group_name_param = ParameterString(
        name = "ModelPackageGroupName",
        default_value = model_package_group_name
    )
    model_approval_status_param = ParameterString(
        name = "ModelApprovalStatus",
        default_value = "PendingManualApproval"
    )

    # Step 1: Data preprocessing
    print("Creating preprocessing step...")
    sklearn_processor = SKLearnProcessor(
        framework_version = "1.0-1",
        instance_type = process_instance_type_param,
        instance_count = 1,
        base_job_name = f"{pipeline_name}-preprocess",
        sagemaker_session = pipeline_session,
        role = role
    )

    step_preprocess = ProcessingStep(
        name = "PreprocessData",
        processor = sklearn_processor,
        inputs = [
            ProcessingInput(
                source = input_s3_url_param,
                destination = "/opt/ml/processing/input"
            )
        ],
        outputs = [
            ProcessingOutput(
                output_name = "train",
                source = "/opt/ml/processing/train"
            ),
            ProcessingOutput(
                output_name = "test",
                source = "/opt/ml/processing/test"
            ),
            ProcessingOutput(
                output_name = "preprocessor",
                source = "/opt/ml/processing/preprocessor"
            ),
            ProcessingOutput(
                output_name = "metadata",
                source = "/opt/ml/processing/metadata"
            )
        ],
        code = "../src/preprocessing/preprocess.py",
        job_arguments = [
            "--input-data", "/opt/ml/processing/input",
            "--output-dir", "/opt/ml/processing",
            "--use-smote", "true"
        ],
        cache_config = cache_config
    )

    # Step 2: Model training
    print("Creating training step...")
    sklearn_estimator = SKLearn(
        entry_point = "train.py",
        source_dir = "../src/training",
        framework_version = "1.0-1",
        py_version = "py3",
        instance_type = train_instance_type_param,
        instance_count = 1,
        sagemaker_session = pipeline_session,
        role = role,
        output_path = output_s3_url,
        base_job_name = f"{pipeline_name}-train",
        hyperparameters = {
            "model_type": model_type_param,
            "n_estimators": 100,
            "max_depth": 15,
            "min_samples_leaf": 4,
            "min_samples_split": 10,
            "max_features": "sqrt",
        }
    )
    step_train = TrainingStep(
        name = "TrainModel",
        estimator = sklearn_estimator,
        inputs = {
            "train": TrainingInput(
                s3_data = step_preprocess.properties.ProcessingOutputConfig.Outputs["train"].S3Output.S3Uri,
                content_type = "text/csv"
            ),
            "test": TrainingInput(
                s3_data = step_preprocess.properties.ProcessingOutputConfig.Outputs["test"].S3Output.S3Uri,
                content_type = "text/csv"
            ),
            "preprocessor": TrainingInput(  # ADD THIS
                s3_data = step_preprocess.properties.ProcessingOutputConfig.Outputs["preprocessor"].S3Output.S3Uri,
                content_type = "application/x-joblib"
        )
        },
        cache_config = cache_config,
    )

    # Step 3: Model evaluation
    print("Creating evaluation step...")
    evaluation_processor = SKLearnProcessor(
        framework_version = "1.0-1",
        instance_type = process_instance_type_param,
        instance_count = 1,
        base_job_name = f"{pipeline_name}-evaluate",
        sagemaker_session = pipeline_session,
        role = role
    )
    evaluation_report = PropertyFile(
        name = "EvaluationReport",
        output_name = "evaluation",
        path = "evaluation_properties.json"
    )
    step_evaluate = ProcessingStep(
        name = "EvaluateModel",
        processor = evaluation_processor,
        inputs = [
            ProcessingInput(
                source = step_train.properties.ModelArtifacts.S3ModelArtifacts,
                destination = "/opt/ml/processing/model"
            ),
            ProcessingInput(
                source = step_preprocess.properties.ProcessingOutputConfig.Outputs["test"].S3Output.S3Uri,
                destination = "/opt/ml/processing/test"
            )
        ],
        outputs = [
            ProcessingOutput(
                output_name = "evaluation",
                source = "/opt/ml/processing/evaluation"
            )
        ],
        code = "../src/training/evaluate.py",
        job_arguments=[
            "--model-path", "/opt/ml/processing/model/model.joblib",
            "--test-data-path", "/opt/ml/processing/test/test.csv",
            "--output-path", "/opt/ml/processing/evaluation"
        ],
        property_files = [evaluation_report],
        cache_config = cache_config,
    )

    # Step 4: Model registration
    print("Creating model registration step...")
    # Get sklearn image URI
    sklearn_image_uri = sagemaker.image_uris.retrieve(
        framework = "sklearn",
        region = region,
        version = "1.0-1"
    )
    registration_processor = SKLearnProcessor(
        framework_version = "1.0-1",
        instance_type = process_instance_type_param,
        instance_count = 1,
        base_job_name = f"{pipeline_name}-register",
        sagemaker_session = pipeline_session,
        role = role
    )
    step_register = ProcessingStep(
        name = "RegisterModel",
        processor = registration_processor,
        inputs = [
            ProcessingInput(
                source = step_evaluate.properties.ProcessingOutputConfig.Outputs["evaluation"].S3Output.S3Uri,
                destination = "/opt/ml/processing/evaluation"
            )
        ],
        outputs = [
            ProcessingOutput(
                output_name = "registration",
                source = "/opt/ml/processing/registration"
            )
        ],
        code = "../src/pipelines/register.py",
        job_arguments = [
            "--model-package-group-name", model_package_group_name_param,
            "--training-job-name", step_train.properties.TrainingJobName,
            "--model-approval-status", model_approval_status_param,
            "--evaluation-results-path", "/opt/ml/processing/evaluation",
            "--model-artifacts-s3-uri", step_train.properties.ModelArtifacts.S3ModelArtifacts,
            "--inference-image-uri", sklearn_image_uri,
            "--output-path", "/opt/ml/processing/registration",
            "--region", region
        ],
        cache_config = cache_config
    )

    # Conditional step - only register if model meets performance threshold
    print("Creating conditional registration step...")
    condition_gte = ConditionGreaterThanOrEqualTo(
        left = JsonGet(
            step_name = step_evaluate.name,
            property_file = evaluation_report,
            json_path = "classification_metrics.auc_score.value"
        ),
        right = test_score_threshold_param,
    )
    # Fail step for low performance models
    step_fail = FailStep(
        name = "ModelPerformanceFail",
        error_message = "Model performance is below threshold. Check evaluation report for AUC score details."
    )

    step_conditional_register = ConditionStep(
        name = "CheckModelPerformance",
        conditions = [condition_gte],
        if_steps = [step_register],
        else_steps = [step_fail]
    )

    # Create pipeline
    print("Creating pipeline object...")
    pipeline = Pipeline(
        name = pipeline_name,
        parameters = [
            input_s3_url_param,
            process_instance_type_param,
            train_instance_type_param,
            model_type_param,
            model_approval_status_param,
            test_score_threshold_param,
            model_package_group_name_param,
        ],
        steps = [
            step_preprocess,
            step_train,
            step_evaluate,
            step_conditional_register
        ],
        sagemaker_session = pipeline_session,
        pipeline_definition_config = PipelineDefinitionConfig(
            use_custom_job_prefix = True
        )
    )
    print(f"Pipeline created successfully!")
    return pipeline

if __name__ == "__main__":
    # Use Config for centralized configuration management
    import sys
    sys.path.append('..')
    from config import Config

    config = Config()

    pipeline = create_pipeline(
        region = config.aws_region,
        role = config.sagemaker_role,
        bucket_name = config.bucket_name,
        input_s3_url = f"{config.s3_data_uri}/splitted/train_data.csv",
        pipeline_name = config.pipeline_name,
        bucket_prefix = config.bucket_prefix,
        model_package_group_name = config.model_package_group_name,
        model_type = config.default_model_type,
        test_score_threshold = config.min_test_score_threshold
    )

    print(f"Pipeline created: {pipeline.name}")
    pipeline_definition = pipeline.definition()
    print("Pipeline definition generated successfully!")