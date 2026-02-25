# ML Recipe Recommender and Nutrition Analyzer

A machine learning project that analyzes ingredient combinations and provides predictions, nutritional insights, and similarity-based recommendations.

## Description

This project implements a data-driven pipeline that processes ingredient lists and produces:

- a predicted quality category for a potential food item;
- estimated nutrient values expressed as daily intake percentages;
- similar items identified from a dataset using feature similarity.

## Components

- `recipes.ipynb` — data processing, feature construction, model experiments, and evaluation;
- `recipes.py` — core logic for prediction, data handling, and similarity computation;
- `nutritionist.py` — command-line interface;
- `data/` — prepared data and model artifacts.

## Approach

- categorical ingredient features encoded as binary vectors;
- supervised learning models evaluated with cross-validation;
- ensemble methods for performance improvement;
- normalized nutritional values from external data sources;
- similarity search using feature overlap measures.
