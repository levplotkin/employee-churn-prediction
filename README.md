# Employee Churn Prediction

### Notes
- try use LLM for feature pipeline
- use great expectations to validate the data
- use evidently to detect data drift
- data leakage detection

### Feature Pipeline (Stages)
- Raw Data
  - Ingestion
  - Storage
  - Schema
- Clean Data
  - Removing duplicates
  - Handling irrelevant data
  - Handling incorrect data
  - Handling inconsistencies
- Preprocess Data
  - Missing values
  - Outliers
  - Normalization
  - Scaling
- Feature Engineering
  - Feature Selection
  - Feature Extraction
  - Enrichment
  - Imbalanced data
  - Feature Construction
    - Continuous to categorical
    - Encoding:
      - Temporal
      - Cyclical
      - Spatial
      - Categorical
    - Dimensionality reduction
  - Feature store
    - Evaluation
    - Adopt

### Dataset
implement Dataset with (pick one of the following):
- Kedro https://huggingface.co/docs/datasets/en/index
- Huggingface https://docs.kedro.org/projects/kedro-datasets/en/kedro-datasets-5.0.0/
- Other

### Pipeline:
  - evaluate tools
  - adopt
