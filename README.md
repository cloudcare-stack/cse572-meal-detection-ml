# cse572-meal-detection-ml
Machine learning model to detect meal vs no-meal from CGM time-series data

# Meal Detection using Machine Learning (CSE 572)

## Overview
This project builds a machine learning model to classify whether a person has eaten a meal based on continuous glucose monitor (CGM) time-series data.

## Features
- Time-series data extraction (meal & no-meal windows)
- Feature engineering (mean, std, max, min, slope)
- Decision Tree classifier
- Model evaluation using cross-validation

## Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn

## How to Run

```bash
python3 train.py
python3 test.py