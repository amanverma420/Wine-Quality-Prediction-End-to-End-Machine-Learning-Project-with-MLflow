# 🍷 Wine Quality Prediction: End-to-End Machine Learning Project with MLflow

[![Python Version](https://img.shields.io/badge/python-3.8-blue.svg)](https://www.python.org/)
[![MLflow](https://img.shields.io/badge/MLflow-v2.2.2-orange.svg)](https://mlflow.org/)
[![Framework](https://img.shields.io/badge/Framework-Flask-red.svg)](https://flask.palletsprojects.com/)
[![AWS](https://img.shields.io/badge/AWS-EC2%20%26%20ECR-yellow.svg)](https://aws.amazon.com/)
[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-brightgreen.svg)](https://github.com/features/actions)

An industrial-grade, modular, end-to-end Machine Learning project to predict wine quality based on its physicochemical properties. This project incorporates standard industry practices: configuration/schema management, strict parameter control, experiment tracking with **MLflow**, and a complete CI/CD deployment pipeline to **AWS (EC2 & ECR)** using **GitHub Actions**.

---

## 📐 Project Architecture & Pipeline

```mermaid
graph TD
    A[Data Source: Git Zip] -->|01. Ingestion| B(Data Ingestion)
    B -->|02. Validation| C(Data Validation against Schema)
    C -->|03. Transformation| D(Data Transformation Train/Test Split)
    D -->|04. Training| E(Model Training ElasticNet)
    E -->|05. Evaluation| F(Model Evaluation MLflow & Local Metrics)
    F -->|Log Metrics/Params| G[MLflow Tracking Server / Dagshub]
    F -->|Save Model| H[artifacts/model_trainer/model.joblib]
    H -->|Inference| I[Flask Web Application]
```

### 🗂️ Directory Structure

```text
├── .github/workflows/      # GitHub Action CI/CD workflow configurations
├── config/
│   └── config.yaml         # Configuration paths for all pipeline components
├── research/               # Jupyter Notebook research drafts
├── src/mlProject/          # Main python package
│   ├── components/         # Pipeline stages implementation (Ingestion, Validation, Transformation, etc.)
│   ├── config/             # Configuration Manager
│   ├── constants/          # Constant variables
│   ├── entity/             # Data class configuration entities
│   ├── pipeline/           # Scripts execution for training & prediction pipelines
│   └── utils/              # Helper utility scripts
├── templates/              # HTML Templates for Flask Web App
├── app.py                  # Flask Web application entrypoint
├── main.py                 # Pipeline execution runner
├── params.yaml             # Hyperparameters (ElasticNet alpha, l1_ratio)
├── schema.yaml             # Strict data validation schema & target column definitions
├── requirements.txt        # Third-party dependencies
└── setup.py                # Python packaging configuration
```

---

## ⚙️ Standard Workflow for Updating Code

To add new features or modify the ML pipelines, follow this sequence:

1. Update `config/config.yaml` to specify artifact directories and configurations.
2. Update `schema.yaml` to define strict columns, types, and the target column.
3. Update `params.yaml` to configure model hyperparameters.
4. Update the entities in `src/mlProject/entity/config_entity.py`.
5. Update the configuration manager in `src/mlProject/config/configuration.py`.
6. Update the components under `src/mlProject/components/`.
7. Update the execution pipeline under `src/mlProject/pipeline/`.
8. Update the main coordinator `main.py`.
9. Update the Flask web app `app.py`.

---

## 🚀 How to Run Locally

### Prerequisites

- Conda or virtualenv installed on your machine.
- Python 3.8

### 1. Setup the Environment

Clone the repository and create a clean conda environment:

```bash
git clone https://github.com/amanverma420/wine-quality-prediction.git
cd wine-quality-prediction

# Create env
conda create -n mlproj python=3.8 -y
conda activate mlproj
```

### 2. Install Dependencies

Install the requirements and the internal python package `mlProject`:

```bash
pip install -r requirements.txt
```

### 3. Run the Training Pipeline

Execute the full training pipeline, which triggers data ingestion, schema validation, data splitting, model training, and evaluation reporting:

```bash
python main.py
```

### 4. Run the Web App

Launch the Flask web server to access the model inference interface:

```bash
python app.py
```

- **Inference Page:** Open your browser and navigate to `http://localhost:8080/`. You can input new wine parameters to predict the wine quality score instantly.
- **Trigger Training via API:** Navigating to `http://localhost:8080/train` executes the `main.py` pipeline synchronously.

---

## 📊 Experiment Tracking with MLflow & DagsHub

This project logs model hyperparameters (`alpha`, `l1_ratio`), metrics (`rmse`, `mae`, `r2`), and saves the trained models inside MLflow.

### Local Tracking
To run the MLflow UI locally and view all local metrics:
```bash
mlflow ui
```
Open your browser at `http://localhost:5000` to visualize charts, run comparisons, and access registered model artifacts.

### Remote Tracking with DagsHub
We use DagsHub as the remote hosting server for MLflow. To track metrics remotely:

1. Export your tracking credentials to your environment variables:
   ```bash
   # Linux/macOS
   export MLFLOW_TRACKING_URI=https://dagshub.com/entbappy/End-to-end-Machine-Learning-Project-with-MLflow.mlflow
   export MLFLOW_TRACKING_USERNAME=entbappy
   export MLFLOW_TRACKING_PASSWORD=your_dagshub_token

   # Windows (Command Prompt)
   set MLFLOW_TRACKING_URI=https://dagshub.com/entbappy/End-to-end-Machine-Learning-Project-with-MLflow.mlflow
   set MLFLOW_TRACKING_USERNAME=entbappy
   set MLFLOW_TRACKING_PASSWORD=your_dagshub_token

   # Windows (PowerShell)
   $env:MLFLOW_TRACKING_URI="https://dagshub.com/entbappy/End-to-end-Machine-Learning-Project-with-MLflow.mlflow"
   $env:MLFLOW_TRACKING_USERNAME="entbappy"
   $env:MLFLOW_TRACKING_PASSWORD="your_dagshub_token"
   ```

2. Execute the evaluation/training script. The model will automatically register in the DagsHub MLflow server:
   ```bash
   python main.py
   ```

---

## ☁️ Continuous Deployment to AWS (EC2 & ECR)

The CI/CD pipeline built with GitHub Actions automatically builds the Docker image, pushes it to AWS ECR, and deploys it on an AWS EC2 instance.

### Step 1: AWS Credentials & IAM Configuration
1. Login to the AWS Console.
2. Create an IAM User with the following policies:
   - `AmazonEC2ContainerRegistryFullAccess`
   - `AmazonEC2FullAccess`
3. Save the generated `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.

### Step 2: Set up AWS ECR
1. Create a Private Repository in Elastic Container Registry (ECR).
2. Save the repository URI (e.g., `566373416292.dkr.ecr.ap-south-1.amazonaws.com/mlproj`).

### Step 3: Launch & Setup AWS EC2 (Ubuntu)
1. Launch an EC2 Ubuntu virtual machine.
2. Install Docker on the EC2 machine:
   ```bash
   sudo apt-get update -y
   sudo apt-get upgrade -y
   curl -fsSL https://get.docker.com -o get-docker.sh
   sudo sh get-docker.sh
   sudo usermod -aG docker ubuntu
   newgrp docker
   ```
3. Configure the EC2 instance as a GitHub Actions **Self-hosted Runner**:
   - Go to your repository settings -> Actions -> Runners -> New self-hosted runner.
   - Choose `Linux`, and run the commands provided sequentially on your EC2 terminal.

### Step 4: Configure GitHub Secrets
Add the following secrets under **Settings > Secrets and variables > Actions**:
- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`
- `AWS_REGION` = `us-east-1` (or your ECR region)
- `AWS_ECR_LOGIN_URI` = `YOUR_ACCOUNT_ID.dkr.ecr.YOUR_REGION.amazonaws.com`
- `ECR_REPOSITORY_NAME` = `YOUR_ECR_REPO_NAME`
