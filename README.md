# Skyline-GNN

Framework for Skyline Path Queries (SPQ) on road networks using hierarchical indexing and Graph Neural Networks, based on the paper **"Backbone Index and GNN Models for Skyline Path Query Evaluation over Multi-cost Road Networks"** (Gong et al., ACM TSAS 2024).

## Modules

### Data
- Robust loaders for road networks sourced from [University of Utah Spatial Datasets](https://users.cs.utah.edu/~lifeifei/SpatialDataset.htm) (California, Oldenburg, San Joaquin) and synthetic graph generation utilities.

### Indexing
- Creating multi-level hierarchical backbone index using graph clustering and node summarization techniques.

### Models
- Contains the GNN architecture designed to learn and predict optimal skyline paths.
- Manages the complete deep learning pipeline, including automated dataset creation, model training, and performance evaluation.

### Queries
- For executing backbone-based skyline queries to find non-dominated paths between node pairs.

## How to Run

To execute the full pipeline—including data loading, index building, historical query generation, GNN training, and inference—run:

```bash
python main.py
```