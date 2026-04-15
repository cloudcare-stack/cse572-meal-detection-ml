'''
Purpose: Train a machine learning model to detect meals based on the provided dataset.
This script performs the following steps:
1. Loads the dataset from a specified path.
2. Preprocesses the data (e.g., handling missing values, encoding categorical variables).
3. Splits the data into training and testing sets.
4. Trains a machine learning model (e.g., Random Forest, SVM) on the training data.
5. Evaluates the model's performance on the testing set using appropriate metrics (e.g., accuracy, precision, recall).
6. Saves the trained model to a file for future use.

Note: Ensure that the required libraries (pandas, numpy, scikit-learn, scipy) are installed before running this script.

Author: Colin Mcateer
Date: 2026-14-04

Objective: Develop code to train a machine learning model and access the dataset for meal detection.

Requirements: - Python 3.x
              - pandas
              - numpy
              - scikit-learn
              - scipy
'''

import pandas as pd
import numpy as np
import pickle
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split



# --------- Feature Extraction ----------
def extract_features(data):
    # Extract features from the raw CGM data for each meal/no-meal window
    features = []

    # Handle missing values and extract statistical features
    for row in data:
        row = pd.Series(row, dtype="float64")

        # If there are too many missing values, skip this row
        if row.isna().sum() > 6:
            continue

        # Interpolate missing values and fill any remaining NaNs
        row = row.interpolate(limit_direction="both").bfill().ffill()

        # Convert to numpy array for feature calculations
        arr = row.to_numpy()

        # Extract features: mean, std, max, min, range, slope
        mean = np.mean(arr)
        std = np.std(arr)
        maximum = np.max(arr)
        minimum = np.min(arr)
        rng = maximum - minimum
        slope = np.polyfit(np.arange(len(arr)), arr, 1)[0]

        # Append the features for this row
        features.append([mean, std, maximum, minimum, rng, slope])

    # Return the features as a numpy array
    return np.array(features)

# --------- Data Preprocessing ----------
def clean_datetime(df):
    # Clean and combine Date and Time columns into a single datetime column
    df = df.copy()

    # Ensure Date and Time columns are strings and strip any whitespace
    df["Date"] = df["Date"].astype(str).str.strip()
    df["Time"] = df["Time"].astype(str).str.strip()

    # Combine Date and Time into a single datetime column, handling errors gracefully
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        errors="coerce",
        format="mixed"
    )

    # Drop rows where datetime conversion failed
    df = df.dropna(subset=["datetime"])
    return df

# --------- Identify Carb Column ----------
def get_carb_column(insulin):
    # Identify the column in the insulin dataset that contains carbohydrate intake information
    for col in insulin.columns:
        # Check if the column name contains "carb" (case-insensitive)
        if "carb" in col.lower():
            return col
    raise KeyError("Could not find carb input column in insulin file.")

# --------- Load Data ----------
# Load CGM and insulin data for both patients
cgm1 = pd.read_csv("CGMData.csv", low_memory=False)
insulin1 = pd.read_csv("InsulinData.csv", low_memory=False)
# Note: The file paths may need to be adjusted based on your directory structure
cgm2 = pd.read_csv("CGM_patient2.csv", low_memory=False)
insulin2 = pd.read_csv("Insulin_patient2.csv", low_memory=False)


# --------- Prepare Data ----------
def prepare_data(cgm, insulin):
    # Prepare the data by aligning CGM readings with meal times based on insulin data
    cgm = clean_datetime(cgm)
    insulin = clean_datetime(insulin)

    # Sort both datasets by datetime to ensure proper alignment
    cgm = cgm.sort_values(by="datetime").reset_index(drop=True)
    insulin = insulin.sort_values(by="datetime").reset_index(drop=True)

    # Identify the carbohydrate column in the insulin dataset
    carb_col = get_carb_column(insulin)

    # Convert the carbohydrate column to numeric, coercing errors to NaN
    insulin[carb_col] = pd.to_numeric(insulin[carb_col], errors="coerce")

    # Identify meal times based on insulin data where carbohydrate intake is recorded
    meal_times = insulin[
        insulin[carb_col].notna() & (insulin[carb_col] > 0)
    ]["datetime"].tolist()

    # Create meal and no-meal datasets based on the identified meal times
    meal_data = []
    no_meal_data = []

    # Identify the glucose column in the CGM dataset (case-insensitive search)
    glucose_col = "Sensor Glucose (mg/dL)"
    if glucose_col not in cgm.columns:
        for col in cgm.columns:
            if "glucose" in col.lower():
                glucose_col = col
                break

    # Filter meal times to ensure they are at least 2 hours apart to avoid overlapping meal windows
    valid_meal_times = []
    for tm in meal_times:
        if not valid_meal_times:
            valid_meal_times.append(tm)
        else:
            if (tm - valid_meal_times[-1]).total_seconds() >= 2 * 3600:
                valid_meal_times.append(tm)

    # Extract meal and no-meal windows based on the valid meal times
    for i, tm in enumerate(valid_meal_times):
        meal_start = tm - pd.Timedelta(minutes=30)
        meal_end = tm + pd.Timedelta(hours=2)

        meal_window = cgm[
            (cgm["datetime"] >= meal_start) &
            (cgm["datetime"] < meal_end)
        ][glucose_col].tolist()

        if len(meal_window) >= 30:
            meal_data.append(meal_window[:30])

        no_meal_start = tm + pd.Timedelta(hours=2)

        if i < len(valid_meal_times) - 1:
            next_meal = valid_meal_times[i + 1]
            gap_hours = (next_meal - no_meal_start).total_seconds() / 3600.0

            if gap_hours >= 2:
                no_meal_end = no_meal_start + pd.Timedelta(hours=2)
                no_meal_window = cgm[
                    (cgm["datetime"] >= no_meal_start) &
                    (cgm["datetime"] < no_meal_end)
                ][glucose_col].tolist()

                if len(no_meal_window) >= 24:
                    no_meal_data.append(no_meal_window[:24])

    return meal_data, no_meal_data


# ---------- Extract ----------
meal1, nomeal1 = prepare_data(cgm1, insulin1)
meal2, nomeal2 = prepare_data(cgm2, insulin2)

meal_data = meal1 + meal2
no_meal_data = nomeal1 + nomeal2


# ---------- Feature Extraction ----------
meal_features = extract_features(meal_data)
no_meal_features = extract_features(no_meal_data)


# ---------- Labels ----------
X = np.vstack((meal_features, no_meal_features))
y = np.array([1]*len(meal_features) + [0]*len(no_meal_features))


# ---------- Train ----------
# Train a Decision Tree Classifier on the extracted features and labels
model = DecisionTreeClassifier()
model.fit(X, y)


# ---------- Save Model ----------
# Save the trained model to a file using pickle for future use in prediction
pickle.dump(model, open("model.pkl", "wb"))