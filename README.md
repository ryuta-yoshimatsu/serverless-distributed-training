# Serverless Distributed Training

A comprehensive framework for training 100 machine learning models in parallel using Databricks Lakeflow Jobs and Asset Bundles. This project demonstrates how to efficiently train multiple models with different architectures and hyperparameters using Databricks Serverless compute.

## Overview

This project implements a distributed training pipeline that:

1. **Generates a synthetic dataset** for binary classification with 100 features
2. **Trains 100 different models** in parallel across 5 model families:
   - Logistic Regression (20 models)
   - Random Forest (20 models)
   - Support Vector Machine (SVM) (20 models)
   - LightGBM (20 models)
   - PyTorch Neural Networks (20 models)
3. **Optimizes compute resources** by assigning appropriate instance types:
   - CPU Small (i3.xlarge): Logistic Regression, SVM
   - CPU Large (i3.2xlarge): Random Forest, LightGBM
   - GPU (g4dn.xlarge): PyTorch models
4. **Tracks all experiments** using MLflow

## Project Structure

```
serverless_distributed_training/
├── src/serverless_distributed_training/
│   ├── __init__.py              # Package initialization
│   ├── config.py                # Model configurations (100 models)
│   ├── data_generator.py        # Synthetic dataset generation
│   ├── train.py                 # Main training entry point
│   └── models/                  # Model training implementations
│       ├── __init__.py
│       ├── logistic_regression.py
│       ├── random_forest.py
│       ├── svm.py
│       ├── lightgbm_model.py
│       └── pytorch_model.py
├── resources/
│   └── serverless_distributed_training.job.yml  # Job configuration (101 tasks)
├── databricks.yml               # Asset Bundle configuration
├── pyproject.toml              # Project dependencies
└── README.md
```

## Model Configurations

### Distribution Across Model Families

Each model family has 20 different configurations with varying hyperparameters:

| Model Family | Model IDs | Compute Type | Instance Type |
|-------------|-----------|--------------|---------------|
| Logistic Regression | 0-19 | CPU Small | i3.xlarge |
| Random Forest | 20-39 | CPU Large | i3.2xlarge |
| SVM | 40-59 | CPU Small | i3.xlarge |
| LightGBM | 60-79 | CPU Large | i3.2xlarge |
| PyTorch | 80-99 | GPU | g4dn.xlarge |

### Example Hyperparameter Variations

**Logistic Regression:**
- C: [0.001, 0.01, 0.1, 1.0, 10.0]
- Penalty: ['l1', 'l2']
- Max iterations: [1000-2900]

**Random Forest:**
- n_estimators: [50, 100, 200, 300, 500]
- max_depth: [5, 10, 15, 20, None]
- min_samples_split: [2, 5, 10]

**PyTorch:**
- Hidden layers: [[128,64], [256,128,64], [512,256,128], ...]
- Learning rate: [0.0001, 0.0005, 0.001, 0.005, 0.01]
- Batch size: [32, 64, 128, 256]

## Prerequisites

- Databricks workspace with Unity Catalog enabled
- Databricks CLI installed and configured
- Python 3.11 or higher
- `uv` package manager (or `pip`)

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd serverless_distributed_training
```

2. Install dependencies:
```bash
uv sync
# or
pip install -e .
```

3. Configure Databricks CLI:
```bash
databricks configure
```

## Deployment

### Step 1: Validate the Asset Bundle

```bash
databricks bundle validate
```

### Step 2: Deploy to Development

```bash
databricks bundle deploy -t dev
```

This will:
- Build the Python wheel package
- Upload the wheel to Databricks
- Create/update the job configuration with 101 tasks (1 data generation + 100 training tasks)

### Step 3: Run the Job

```bash
databricks bundle run serverless_distributed_training_job -t dev
```

Or use the Databricks UI:
1. Navigate to **Workflows** in your Databricks workspace
2. Find the job named `[dev <username>] serverless_distributed_training_job`
3. Click **Run Now**

### Step 4: Monitor Progress

1. Go to the job run page in the Databricks UI
2. View the task graph showing all 101 tasks
3. Monitor individual task logs and metrics
4. Check MLflow experiment: `/Shared/distributed_model_training`

## Production Deployment

To deploy to production:

```bash
databricks bundle deploy -t prod
databricks bundle run serverless_distributed_training_job -t prod
```

## Dataset

The synthetic dataset is created with the following specifications:
- **Samples:** 10,000
- **Features:** 100
- **Informative features:** 50
- **Redundant features:** 30
- **Classes:** 2 (binary classification)
- **Table location:** `ml_training.synthetic_binary_classification`

## Results and Experiment Tracking

All models are tracked in MLflow with:
- Model hyperparameters
- Performance metrics (accuracy, precision, recall, F1, ROC-AUC)
- Model artifacts
- Training metadata

Access the MLflow UI:
1. Navigate to **Machine Learning** > **Experiments** in Databricks
2. Open the experiment: `/Shared/distributed_model_training`
3. Compare all 100 model runs
4. Sort by metrics to find the best performing model

## Job Configuration Details

### Job Clusters

The job defines 3 cluster configurations:
- **cpu_small_cluster:** For lightweight models (Logistic Regression, SVM)
- **cpu_large_cluster:** For tree-based models (Random Forest, LightGBM)
- **gpu_cluster:** For deep learning models (PyTorch)

### Task Dependencies

All 100 training tasks depend on the `generate_dataset` task, ensuring:
1. Data is created first
2. All training tasks run in parallel after data generation
3. Maximum parallelism for model training

### Resource Optimization

Each model family runs on its optimal compute configuration:
- **Logistic Regression & SVM:** CPU-optimized, single-node (4 cores)
- **Random Forest & LightGBM:** CPU-optimized, single-node (8 cores)
- **PyTorch:** GPU-enabled, single-node (1 GPU + 4 cores)

## Development

### Running Locally

Generate dataset:
```bash
python -m serverless_distributed_training.data_generator
```

Train a single model:
```bash
python -m serverless_distributed_training.train --model_id 0
```

### Testing Configurations

```bash
# View all model configurations
python -m serverless_distributed_training.config
```

### Running Tests

```bash
pytest tests/
```

## Cost Optimization

This architecture optimizes costs by:
1. Using serverless compute (no cluster idle time)
2. Right-sizing instance types per model family
3. Running tasks in parallel (faster completion)
4. Single-node clusters (no multi-node overhead)

## Customization

### Adding More Models

1. Edit `src/serverless_distributed_training/config.py`
2. Add new configurations to `generate_model_configs()`
3. Update `resources/serverless_distributed_training.job.yml` with new tasks

### Using Your Own Dataset

1. Replace `data_generator.py` logic
2. Update the table name in `train.py`
3. Ensure the same feature structure (100 features)

### Changing Model Families

1. Add new model training script in `models/`
2. Import in `models/__init__.py`
3. Update the dispatcher in `train.py`
4. Add configurations in `config.py`

## Troubleshooting

### Build Failures

If `databricks bundle deploy` fails:
```bash
# Clean and rebuild
rm -rf dist/
uv build --wheel
```

### Job Failures

Check logs in the Databricks UI:
1. Navigate to the failed task
2. View the task log
3. Check for missing dependencies or configuration errors

### MLflow Experiment Not Found

Ensure the experiment path exists:
```python
import mlflow
mlflow.set_experiment("/Shared/distributed_model_training")
```

## Architecture Benefits

1. **Scalability:** Easily scale to 1000+ models by adding more tasks
2. **Efficiency:** Parallel execution reduces total training time
3. **Cost-effectiveness:** Serverless compute and right-sized instances
4. **Reproducibility:** All configurations and models tracked in MLflow
5. **Maintainability:** Clean separation of concerns with modular code

## License

This project is licensed under the MIT License.

## Contributing

Contributions are welcome! Please submit a pull request or open an issue.

## Contact

For questions or support, contact: ryuta.yoshimatsu@databricks.com
