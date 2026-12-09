"""
Configuration Management for MLOps Pipeline

This module provides centralized configuration with a clean separation:
- .env file: ONLY for secrets (AWS Account ID, Role ARN, Access Keys)
- config.py: All other settings with sensible defaults

Priority order:
1. Environment variables (.env file)
2. AWS Secrets Manager (production)
3. Hard-coded defaults (for non-sensitive config)

Security Best Practices:
- .env should ONLY contain secrets (2 required values minimum)
- NEVER commit .env files to git
- Use AWS Secrets Manager for production
- Use IAM roles instead of access keys when possible
"""

import os
from pathlib import Path
from typing import Optional
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Config:
    """
    Centralized configuration management

    MINIMAL .env FILE (only 2 lines required):
        AWS_ACCOUNT_ID=123456789012
        SAGEMAKER_ROLE_ARN=arn:aws:iam::123456789012:role/SageMakerExecutionRole

    Optional (only if using monitoring with Lambda):
        LAMBDA_RETRAIN_ARN=arn:aws:lambda:us-east-1:123456789012:function:drift-retrain-trigger

    Everything else has sensible defaults!

    AWS Authentication:
        - You DON'T need AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY if:
          ✅ You ran `aws configure` (credentials in ~/.aws/credentials)
          ✅ You're in SageMaker Studio/Notebook (automatic IAM role)
          ✅ You're on EC2 instance (automatic IAM role)
        - Only add access keys to .env as a LAST RESORT

    Usage:
        from src.config import Config
        config = Config()

        # From .env (required):
        account_id = config.aws_account_id
        role = config.sagemaker_role

        # Auto-generated (no .env needed):
        bucket = config.bucket_name  # sagemaker-us-east-1-123456789012
        s3_uri = config.s3_base_uri  # s3://sagemaker-.../bank-credit-scoring
    """

    def __init__(self, env_file: Optional[str] = None):
        """
        Initialize configuration

        Args:
            env_file: Path to .env file (defaults to project root/.env)
        """
        # Load environment variables from .env file
        self._load_env_file(env_file)

        # Validate required configuration
        self._validate_config()

    def _load_env_file(self, env_file: Optional[str] = None):
        """Load environment variables from .env file"""
        try:
            from dotenv import load_dotenv

            if env_file:
                env_path = Path(env_file)
            else:
                # Look for .env in project root
                project_root = Path(__file__).parent.parent
                env_path = project_root / '.env'

            if env_path.exists():
                load_dotenv(env_path)
                logger.info(f"✅ Loaded environment from: {env_path}")
            else:
                logger.warning(f"⚠️  No .env file found at: {env_path}")
                logger.warning("   Using environment variables or defaults")
        except ImportError:
            logger.warning("⚠️  python-dotenv not installed. Install with: pip install python-dotenv")
            logger.warning("   Using environment variables or defaults")

    def _validate_config(self):
        """Validate that required secrets are present"""
        # Only validate actual secrets, not configuration
        required_secrets = ['AWS_ACCOUNT_ID', 'SAGEMAKER_ROLE_ARN']
        missing = [var for var in required_secrets if not os.getenv(var)]

        if missing:
            raise ValueError(
                f"❌ Missing required secrets: {', '.join(missing)}\n"
                f"   Please create a .env file. See .env.example for template.\n"
                f"   Run: cp .env.example .env"
            )

    # ========================================
    # AWS Core Configuration
    # ========================================
    # These come from .env file (required secrets)

    @property
    def aws_account_id(self) -> str:
        """AWS Account ID (12-digit number) - FROM .env (required)"""
        return os.getenv('AWS_ACCOUNT_ID')

    @property
    def aws_region(self) -> str:
        """AWS Region - DEFAULT: us-east-1 (override in .env if needed)"""
        return os.getenv('AWS_REGION', 'us-east-1')

    @property
    def sagemaker_role(self) -> str:
        """SageMaker Execution Role ARN - FROM .env (required)"""
        return os.getenv('SAGEMAKER_ROLE_ARN')

    @property
    def aws_access_key_id(self) -> Optional[str]:
        """
        AWS Access Key ID - RARELY NEEDED!

        Only returns value if set in .env (not recommended).
        Prefer using `aws configure` or IAM roles instead.
        """
        return os.getenv('AWS_ACCESS_KEY_ID')

    @property
    def aws_secret_access_key(self) -> Optional[str]:
        """
        AWS Secret Access Key - RARELY NEEDED!

        Only returns value if set in .env (not recommended).
        Prefer using `aws configure` or IAM roles instead.
        """
        return os.getenv('AWS_SECRET_ACCESS_KEY')

    # ========================================
    # S3 Configuration
    # ========================================
    # These use defaults (not secrets, can override in .env if needed)

    @property
    def bucket_prefix(self) -> str:
        """S3 bucket prefix - DEFAULT: bank-credit-scoring"""
        return os.getenv('BUCKET_PREFIX', 'bank-credit-scoring')

    @property
    def bucket_name(self) -> str:
        """S3 bucket name (auto-generated from account ID and region)"""
        return f"sagemaker-{self.aws_region}-{self.aws_account_id}"

    @property
    def s3_base_uri(self) -> str:
        """Base S3 URI for all artifacts"""
        return f"s3://{self.bucket_name}/{self.bucket_prefix}"

    # ========================================
    # S3 Paths (following project structure)
    # ========================================

    @property
    def s3_data_uri(self) -> str:
        """S3 URI for data storage"""
        return f"{self.s3_base_uri}/data"

    @property
    def s3_output_uri(self) -> str:
        """S3 URI for pipeline outputs"""
        return f"{self.s3_base_uri}/output"

    @property
    def s3_monitoring_uri(self) -> str:
        """S3 URI for monitoring artifacts"""
        return f"{self.s3_base_uri}/monitoring"

    @property
    def s3_endpoints_uri(self) -> str:
        """S3 URI for endpoint artifacts"""
        return f"{self.s3_base_uri}/endpoints"

    # ========================================
    # Pipeline Configuration
    # ========================================
    # These use defaults (override in .env only if you need different names)

    @property
    def pipeline_name(self) -> str:
        """SageMaker Pipeline name - DEFAULT: bank-credit-scoring-train-prod"""
        return os.getenv('PIPELINE_NAME', 'bank-credit-scoring-train-prod')

    @property
    def model_package_group_name(self) -> str:
        """Model Package Group name - DEFAULT: bank-credit-scoring-model-group"""
        return os.getenv('MODEL_PACKAGE_GROUP_NAME', 'bank-credit-scoring-model-group')

    @property
    def endpoint_name(self) -> str:
        """SageMaker Endpoint name - DEFAULT: bank-credit-scoring-prod"""
        return os.getenv('ENDPOINT_NAME', 'bank-credit-scoring-prod')

    # ========================================
    # Model Training Configuration
    # ========================================
    # Sensible defaults for model training

    @property
    def default_model_type(self) -> str:
        """Default model type - DEFAULT: random-forest"""
        return os.getenv('DEFAULT_MODEL_TYPE', 'random-forest')

    @property
    def min_test_score_threshold(self) -> float:
        """Minimum test score threshold - DEFAULT: 0.75"""
        return float(os.getenv('MIN_TEST_SCORE_THRESHOLD', '0.75'))

    # ========================================
    # Monitoring Configuration
    # ========================================
    # Monitoring settings with defaults

    @property
    def drift_threshold(self) -> float:
        """Drift detection threshold - DEFAULT: 0.15"""
        return float(os.getenv('DRIFT_THRESHOLD', '0.15'))

    @property
    def monitoring_schedule_name(self) -> str:
        """Model monitoring schedule name (auto-generated)"""
        return f"{self.endpoint_name}-monitor"

    @property
    def cloudwatch_alarm_name(self) -> str:
        """CloudWatch alarm name (auto-generated or from .env)"""
        return os.getenv('CLOUDWATCH_ALARM_NAME', f'{self.endpoint_name}-drift-alarm')

    # ========================================
    # Lambda & Notifications (Optional)
    # ========================================
    # These are optional - only set if using these features

    @property
    def lambda_retrain_arn(self) -> Optional[str]:
        """Lambda function ARN - FROM .env (optional, only if using Lambda trigger)"""
        return os.getenv('LAMBDA_RETRAIN_ARN')

    @property
    def sns_topic_arn(self) -> Optional[str]:
        """SNS Topic ARN - FROM .env (optional, only if using notifications)"""
        return os.getenv('SNS_TOPIC_ARN')

    @property
    def notification_email(self) -> Optional[str]:
        """Notification email - FROM .env (optional)"""
        return os.getenv('NOTIFICATION_EMAIL')

    # ========================================
    # Environment
    # ========================================

    @property
    def environment(self) -> str:
        """Environment - DEFAULT: development"""
        return os.getenv('ENVIRONMENT', 'development')

    @property
    def is_production(self) -> bool:
        """Check if running in production"""
        return self.environment.lower() == 'production'

    # ========================================
    # Utility Methods
    # ========================================

    def check_aws_credentials(self) -> bool:
        """
        Check if AWS credentials are properly configured

        Returns:
            True if credentials are working, False otherwise
        """
        try:
            import boto3
            sts = boto3.client('sts')
            identity = sts.get_caller_identity()

            print("\n[SUCCESS] AWS Credentials Working!")
            print(f"   Account: {identity['Account']}")
            print(f"   User/Role ARN: {identity['Arn']}")
            print(f"   Auth Method: ", end="")

            if self.aws_access_key_id:
                print("Access Keys (from .env) [WARNING]")
                print("   Tip: Consider using 'aws configure' or IAM roles instead")
            else:
                print("AWS CLI or IAM Role [RECOMMENDED]")
                print("   Perfect! No access keys needed in .env")

            return True

        except Exception as e:
            print("\n[ERROR] AWS Credentials NOT Configured")
            print(f"   Error: {str(e)}")
            print("\nFix this by running:")
            print("   aws configure")
            print("\n   Or if in SageMaker, ensure your execution role is properly set")
            return False

    def print_config(self, mask_secrets: bool = True):
        """
        Print current configuration (useful for debugging)

        Args:
            mask_secrets: If True, mask sensitive values
        """
        print("\n" + "="*60)
        print("Current Configuration")
        print("="*60)

        print(f"\n[AWS Configuration]")
        print(f"   Account ID: {self.aws_account_id}")
        print(f"   Region: {self.aws_region}")
        if mask_secrets:
            print(f"   SageMaker Role: {self.sagemaker_role[:50]}...")
        else:
            print(f"   SageMaker Role: {self.sagemaker_role}")

        print(f"\n[S3 Configuration]")
        print(f"   Bucket: {self.bucket_name}")
        print(f"   Prefix: {self.bucket_prefix}")
        print(f"   Base URI: {self.s3_base_uri}")

        print(f"\n[Pipeline Configuration]")
        print(f"   Pipeline Name: {self.pipeline_name}")
        print(f"   Model Group: {self.model_package_group_name}")
        print(f"   Endpoint: {self.endpoint_name}")

        print(f"\n[Training Configuration]")
        print(f"   Default Model: {self.default_model_type}")
        print(f"   Min Score Threshold: {self.min_test_score_threshold}")

        print(f"\n[Monitoring Configuration]")
        print(f"   Drift Threshold: {self.drift_threshold}")
        print(f"   Monitoring Schedule: {self.monitoring_schedule_name}")
        print(f"   CloudWatch Alarm: {self.cloudwatch_alarm_name}")

        print(f"\n[Environment]")
        print(f"   Environment: {self.environment}")
        print(f"   Is Production: {self.is_production}")

        print("\n" + "="*60 + "\n")

    def to_dict(self, mask_secrets: bool = True) -> dict:
        """
        Export configuration as dictionary

        Args:
            mask_secrets: If True, mask sensitive values

        Returns:
            Dictionary with all configuration values
        """
        config_dict = {
            'aws_account_id': self.aws_account_id,
            'aws_region': self.aws_region,
            'sagemaker_role': '***' if mask_secrets else self.sagemaker_role,
            'bucket_name': self.bucket_name,
            'bucket_prefix': self.bucket_prefix,
            's3_base_uri': self.s3_base_uri,
            'pipeline_name': self.pipeline_name,
            'model_package_group_name': self.model_package_group_name,
            'endpoint_name': self.endpoint_name,
            'default_model_type': self.default_model_type,
            'min_test_score_threshold': self.min_test_score_threshold,
            'drift_threshold': self.drift_threshold,
            'monitoring_schedule_name': self.monitoring_schedule_name,
            'environment': self.environment,
        }
        return config_dict


# ========================================
# Production: AWS Secrets Manager Support
# ========================================

class ProductionConfig(Config):
    """
    Production configuration with AWS Secrets Manager support

    Usage:
        config = ProductionConfig(secret_name='mlops/production/secrets')
    """

    def __init__(self, secret_name: str = 'mlops/production/secrets', env_file: Optional[str] = None):  # nosec B107 - This is a secret path/name, not a password
        """
        Initialize production configuration

        Args:
            secret_name: Name of secret in AWS Secrets Manager
            env_file: Optional .env file path (fallback)
        """
        self.secret_name = secret_name
        self._secrets_cache = None

        # Try to load from Secrets Manager first, then fall back to .env
        try:
            self._load_secrets_manager()
        except Exception as e:
            logger.warning(f"⚠️  Could not load from Secrets Manager: {e}")
            logger.info("   Falling back to .env file")

        super().__init__(env_file)

    def _load_secrets_manager(self):
        """Load secrets from AWS Secrets Manager"""
        import boto3
        import json
        from botocore.exceptions import ClientError

        session = boto3.session.Session()
        client = session.client(service_name='secretsmanager')

        try:
            get_secret_value_response = client.get_secret_value(SecretId=self.secret_name)
            secret_string = get_secret_value_response['SecretString']
            secrets = json.loads(secret_string)

            # Set secrets as environment variables (highest priority)
            for key, value in secrets.items():
                if value is not None:
                    os.environ[key] = str(value)

            self._secrets_cache = secrets
            logger.info(f"✅ Loaded secrets from AWS Secrets Manager: {self.secret_name}")

        except ClientError as e:
            logger.error(f"❌ Error loading secrets from Secrets Manager: {e}")
            raise


# ========================================
# Convenience function
# ========================================

def get_config(environment: str = None, **kwargs) -> Config:
    """
    Get appropriate configuration based on environment

    Args:
        environment: 'development', 'staging', or 'production'
        **kwargs: Additional arguments for Config initialization

    Returns:
        Config or ProductionConfig instance
    """
    env = environment or os.getenv('ENVIRONMENT', 'development')

    if env.lower() == 'production':
        return ProductionConfig(**kwargs)
    else:
        return Config(**kwargs)


# ========================================
# Example Usage
# ========================================

if __name__ == '__main__':
    print("="*60)
    print("Testing Configuration System")
    print("="*60)

    # Step 1: Check AWS credentials
    print("\n[Step 1] Checking AWS Credentials...")
    config = Config()
    config.check_aws_credentials()

    # Step 2: Print configuration
    print("\n[Step 2] Configuration Details...")
    config.print_config()

    # Step 3: Show what you get auto-generated
    print("\n[Step 3] Auto-Generated Values...")
    print(f"   S3 Bucket: {config.bucket_name}")
    print(f"   S3 Base URI: {config.s3_base_uri}")
    print(f"   Pipeline Name: {config.pipeline_name}")
    print(f"   Endpoint Name: {config.endpoint_name}")

    print("\n" + "="*60)
    print("Configuration test complete!")
    print("="*60)

    # Example: Production with Secrets Manager (commented)
    # config = ProductionConfig(secret_name='mlops/production/secrets')
    # config.print_config()

