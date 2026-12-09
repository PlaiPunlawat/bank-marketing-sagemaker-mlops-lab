# Bank Marketing SageMaker MLOps Lab

Learning lab for the AWS Certified AI Practitioner (AIF-C01) exam.

- `ml/`: SageMaker MLOps pipeline (preprocess, train, evaluate, register, deploy, drift-triggered retrain) on the UCI Bank Marketing dataset.
- `genai/`: Amazon Bedrock labs (prompting, RAG with Knowledge Bases, AgentCore agent, Guardrails, evaluation).

Each lab ends with a teardown step. All AWS resources are tagged `project=bank-marketing-sagemaker-mlops-lab`.

## Data

- Source: UCI Machine Learning Repository, [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), file `bank-additional-full.csv` (41,188 rows, 20 inputs, ordered by date from May 2008 to November 2010). Licensed under CC BY 4.0.
- Download: `sh scripts/download_data.sh`
- Target `y`: whether the client subscribed to a term deposit after a phone campaign.
- Citation: Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
