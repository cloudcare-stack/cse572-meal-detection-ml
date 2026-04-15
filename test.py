import pandas as pd
import numpy as np
import pickle

# ---------- Feature Extraction ----------
def extract_features(data):
    features = []
    for row in data:
        row = np.array(row)

        row = pd.Series(row).interpolate().fillna(method='bfill').fillna(method='ffill')

        mean = np.mean(row)
        std = np.std(row)
        maximum = np.max(row)
        minimum = np.min(row)
        rng = maximum - minimum
        slope = np.polyfit(range(len(row)), row, 1)[0]

        features.append([mean, std, maximum, minimum, rng, slope])

    return np.array(features)


# ---------- Load Test ----------
test = pd.read_csv("test.csv", header=None)

# ---------- Extract Features ----------
X_test = extract_features(test.values)

# ---------- Load Model ----------
model = pickle.load(open("model.pkl", "rb"))

# ---------- Predict ----------
predictions = model.predict(X_test)

# ---------- Save ----------
pd.DataFrame(predictions).to_csv("Result.csv", index=False, header=False)