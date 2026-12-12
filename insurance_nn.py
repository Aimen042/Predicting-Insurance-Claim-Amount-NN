# ==============================================================================
# CCP – Neural Networks & Fuzzy Logic (CSC-449)
# Finance: Predicting Insurance Claim Amount (Regression) and High-Cost Claims (Classification)
# Dataset: Medical Cost Personal Dataset (insurance.csv), 1,338 records, 6 input features.
# Source: Kaggle (mirichoi0218/insurance), originally from *Machine Learning with R* (Brett Lantz).

import os, sys, json, random, warnings
warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):  # avoid UnicodeEncodeError on Windows consoles (cp1252)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
os.makedirs("figures", exist_ok=True)
os.makedirs("models", exist_ok=True)
sns.set_theme(style="whitegrid")

# ==============================================================================
# 1. Dataset loading and understanding

DATA_URL = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
df = pd.read_csv("data/insurance.csv") if os.path.exists("data/insurance.csv") else pd.read_csv(DATA_URL)
print(df.shape)
print(df.head())
print(df.info())
print(df.describe(include="all").T)
print("Missing values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df["charges"], bins=40, kde=True, ax=ax[0]); ax[0].set_title("Distribution of charges (right-skewed)")
sns.histplot(np.log1p(df["charges"]), bins=40, kde=True, ax=ax[1], color="tab:green"); ax[1].set_title("log(1 + charges)")
plt.tight_layout(); plt.savefig("figures/01_charges_distribution.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
sns.scatterplot(data=df, x="age", y="charges", hue="smoker", alpha=.7, ax=ax[0]); ax[0].set_title("Charges vs Age")
sns.scatterplot(data=df, x="bmi", y="charges", hue="smoker", alpha=.7, ax=ax[1]); ax[1].set_title("Charges vs BMI")
sns.boxplot(data=df, x="smoker", y="charges", ax=ax[2]); ax[2].set_title("Charges by smoker status")
plt.tight_layout(); plt.savefig("figures/02_feature_relationships.png", dpi=150); plt.close()

enc = df.copy()
enc["sex"] = (enc["sex"] == "male").astype(int)
enc["smoker"] = (enc["smoker"] == "yes").astype(int)
enc = pd.get_dummies(enc, columns=["region"], dtype=int)
plt.figure(figsize=(9, 7))
sns.heatmap(enc.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix (encoded features)")
plt.tight_layout(); plt.savefig("figures/03_correlation_heatmap.png", dpi=150); plt.close()
print(enc.corr()["charges"].sort_values(ascending=False))

# ==============================================================================
# 2. Preprocessing
# * Remove the 1 duplicate row.
# * No missing values (checked above).
# * Outliers: BMI outliers (IQR rule) are capped (winsorised), not dropped – they are real people.
#   Charges outliers are kept – high claims are exactly what we want to predict; the target is log-transformed instead.
# * Categorical encoding: sex & smoker -> 0/1, region -> one-hot.
# * Split 70/15/15 (stratified on smoker), StandardScaler fitted on TRAIN only (no leakage).
# * Classification target: high_cost = 1 if charges > 75th percentile of TRAINING charges.

df = df.drop_duplicates().reset_index(drop=True)
q1, q3 = df["bmi"].quantile([.25, .75]); iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(f"BMI outliers: {((df.bmi < lo) | (df.bmi > hi)).sum()} capped to [{lo:.2f}, {hi:.2f}]")
df["bmi"] = df["bmi"].clip(lo, hi)

X = df.drop(columns="charges").copy()
X["sex"] = (X["sex"] == "male").astype(int)
X["smoker"] = (X["smoker"] == "yes").astype(int)
X = pd.get_dummies(X, columns=["region"], dtype=int)
FEATURES = list(X.columns)
y_charges = df["charges"].values

idx = np.arange(len(df))
idx_train, idx_tmp = train_test_split(idx, test_size=0.30, random_state=SEED, stratify=X["smoker"])
idx_val, idx_test = train_test_split(idx_tmp, test_size=0.50, random_state=SEED, stratify=X["smoker"].iloc[idx_tmp])
print("Train/Val/Test:", len(idx_train), len(idx_val), len(idx_test))

THRESHOLD = float(np.percentile(y_charges[idx_train], 75))
y_class = (y_charges > THRESHOLD).astype(int)
print(f"High-cost threshold (75th pct of train): {THRESHOLD:,.2f}; positive rate = {y_class.mean():.3f}")

scaler = StandardScaler().fit(X.iloc[idx_train])
Xs = scaler.transform(X)
X_tr, X_va, X_te = Xs[idx_train], Xs[idx_val], Xs[idx_test]
yr_tr, yr_va, yr_te = np.log1p(y_charges[idx_train]), np.log1p(y_charges[idx_val]), np.log1p(y_charges[idx_test])
yc_tr, yc_va, yc_te = y_class[idx_train], y_class[idx_val], y_class[idx_test]
joblib.dump({"scaler": scaler, "features": FEATURES, "threshold": THRESHOLD,
             "bmi_clip": [float(lo), float(hi)]}, "models/preprocessor.pkl")

# ==============================================================================
# 3. Neural network design
# Regression MLP: Input(9) → Dense(64, ReLU) → Dropout(0.1) → Dense(32, ReLU) → Dense(16, ReLU) → Dense(1, linear); loss = MSE on log(charges)
# Classification MLP: Input(9) → Dense(32, ReLU) → Dropout(0.2) → Dense(16, ReLU) → Dense(1, sigmoid); loss = binary cross-entropy
# Both: L2(1e-4), EarlyStopping(patience=30, restore best weights).

def make_opt(name, lr):
    return {"adam": keras.optimizers.Adam, "sgd": lambda learning_rate: keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9),
            "rmsprop": keras.optimizers.RMSprop}[name](learning_rate=lr)

def build_regressor(opt="adam", lr=1e-3):
    m = keras.Sequential([
        layers.Input(shape=(len(FEATURES),)),
        layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.1),
        layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="linear")])
    m.compile(optimizer=make_opt(opt, lr), loss="mse", metrics=["mae"])
    return m

def build_classifier(opt="adam", lr=1e-3):
    m = keras.Sequential([
        layers.Input(shape=(len(FEATURES),)),
        layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.2),
        layers.Dense(16, activation="relu", kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer=make_opt(opt, lr), loss="binary_crossentropy", metrics=["accuracy"])
    return m

def es(): return keras.callbacks.EarlyStopping(monitor="val_loss", patience=30, restore_best_weights=True)

# ==============================================================================
# 4. Hyper-parameter experiments (optimizer × learning rate, then batch size) – chosen on VALIDATION set

results = []
for opt in ["sgd", "adam", "rmsprop"]:
    for lr in [1e-2, 1e-3]:
        tf.random.set_seed(SEED)
        m = build_regressor(opt, lr)
        h = m.fit(X_tr, yr_tr, validation_data=(X_va, yr_va), epochs=400, batch_size=32, verbose=0, callbacks=[es()])
        p = np.expm1(m.predict(X_va, verbose=0).ravel())
        r2 = r2_score(np.expm1(yr_va), p)
        tf.random.set_seed(SEED)
        c = build_classifier(opt, lr)
        hc = c.fit(X_tr, yc_tr, validation_data=(X_va, yc_va), epochs=400, batch_size=32, verbose=0, callbacks=[es()])
        f1 = f1_score(yc_va, (c.predict(X_va, verbose=0).ravel() > .5).astype(int))
        results.append({"optimizer": opt, "lr": lr, "batch": 32, "reg_epochs": len(h.history["loss"]),
                        "val_R2": round(r2, 4), "val_MAE": round(mean_absolute_error(np.expm1(yr_va), p), 1),
                        "clf_epochs": len(hc.history["loss"]), "val_F1": round(f1, 4)})
        print(results[-1])
exp1 = pd.DataFrame(results)
best = exp1.sort_values(["val_R2"], ascending=False).iloc[0]
BEST_OPT, BEST_LR = best["optimizer"], float(best["lr"])
best_c = exp1.sort_values(["val_F1"], ascending=False).iloc[0]
BEST_OPT_C, BEST_LR_C = best_c["optimizer"], float(best_c["lr"])

results_b = []
for bs in [16, 32, 64]:
    tf.random.set_seed(SEED)
    m = build_regressor(BEST_OPT, BEST_LR)
    h = m.fit(X_tr, yr_tr, validation_data=(X_va, yr_va), epochs=400, batch_size=bs, verbose=0, callbacks=[es()])
    p = np.expm1(m.predict(X_va, verbose=0).ravel())
    tf.random.set_seed(SEED)
    c = build_classifier(BEST_OPT_C, BEST_LR_C)
    hc = c.fit(X_tr, yc_tr, validation_data=(X_va, yc_va), epochs=400, batch_size=bs, verbose=0, callbacks=[es()])
    f1 = f1_score(yc_va, (c.predict(X_va, verbose=0).ravel() > .5).astype(int))
    results_b.append({"batch": bs, "reg_epochs": len(h.history["loss"]), "val_R2": round(r2_score(np.expm1(yr_va), p), 4),
                      "clf_epochs": len(hc.history["loss"]), "val_F1": round(f1, 4)})
    print(results_b[-1])
exp2 = pd.DataFrame(results_b)
BEST_BS = int(exp2.sort_values("val_R2", ascending=False).iloc[0]["batch"])
BEST_BS_C = int(exp2.sort_values("val_F1", ascending=False).iloc[0]["batch"])
exp1.to_csv("figures/experiments_optimizer_lr.csv", index=False)
exp2.to_csv("figures/experiments_batch.csv", index=False)
print("Best regression:", BEST_OPT, BEST_LR, BEST_BS, "| Best classification:", BEST_OPT_C, BEST_LR_C, BEST_BS_C)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
lab = exp1["optimizer"] + "\nlr=" + exp1["lr"].astype(str)
ax[0].bar(lab, exp1["val_R2"], color="tab:blue"); ax[0].set_title("Regression: validation R²"); ax[0].set_ylim(0, 1)
ax[1].bar(lab, exp1["val_F1"], color="tab:orange"); ax[1].set_title("Classification: validation F1"); ax[1].set_ylim(0, 1)
plt.tight_layout(); plt.savefig("figures/04_optimizer_experiments.png", dpi=150); plt.close()

# ==============================================================================
# 5. Final training with best settings

tf.random.set_seed(SEED)
reg = build_regressor(BEST_OPT, BEST_LR); reg.summary()
h_reg = reg.fit(X_tr, yr_tr, validation_data=(X_va, yr_va), epochs=400, batch_size=BEST_BS, verbose=0, callbacks=[es()])
tf.random.set_seed(SEED)
clf = build_classifier(BEST_OPT_C, BEST_LR_C); clf.summary()
h_clf = clf.fit(X_tr, yc_tr, validation_data=(X_va, yc_va), epochs=400, batch_size=BEST_BS_C, verbose=0, callbacks=[es()])
reg.save("models/regressor.keras"); clf.save("models/classifier.keras")

fig, ax = plt.subplots(1, 3, figsize=(17, 4))
ax[0].plot(h_reg.history["loss"], label="train"); ax[0].plot(h_reg.history["val_loss"], label="validation")
ax[0].set_title("Regression MLP – loss (MSE on log charges)"); ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].set_yscale("log")
ax[1].plot(h_clf.history["loss"], label="train"); ax[1].plot(h_clf.history["val_loss"], label="validation")
ax[1].set_title("Classification MLP – loss (BCE)"); ax[1].set_xlabel("epoch"); ax[1].legend()
ax[2].plot(h_clf.history["accuracy"], label="train"); ax[2].plot(h_clf.history["val_accuracy"], label="validation")
ax[2].set_title("Classification MLP – accuracy"); ax[2].set_xlabel("epoch"); ax[2].legend()
plt.tight_layout(); plt.savefig("figures/05_training_curves.png", dpi=150); plt.close()

# ==============================================================================
# 6. Evaluation on the held-out TEST set + baselines

y_true = np.expm1(yr_te)
def reg_metrics(name, pred):
    return {"Model": name, "MSE": mean_squared_error(y_true, pred), "RMSE": np.sqrt(mean_squared_error(y_true, pred)),
            "MAE": mean_absolute_error(y_true, pred), "R2": r2_score(y_true, pred)}
p_nn = np.expm1(reg.predict(X_te, verbose=0).ravel())
lr_m = LinearRegression().fit(X_tr, y_charges[idx_train]); p_lr = lr_m.predict(X_te)
rf_m = RandomForestRegressor(n_estimators=300, random_state=SEED).fit(X_tr, y_charges[idx_train]); p_rf = rf_m.predict(X_te)
reg_table = pd.DataFrame([reg_metrics("MLP (Neural Network)", p_nn), reg_metrics("Linear Regression", p_lr),
                          reg_metrics("Random Forest", p_rf)]).round(3)
print(reg_table.to_string(index=False))

def clf_metrics(name, pred):
    return {"Model": name, "Accuracy": accuracy_score(yc_te, pred), "Precision": precision_score(yc_te, pred),
            "Recall": recall_score(yc_te, pred), "F1": f1_score(yc_te, pred)}
c_nn = (clf.predict(X_te, verbose=0).ravel() > .5).astype(int)
lg = LogisticRegression(max_iter=1000).fit(X_tr, yc_tr); c_lg = lg.predict(X_te)
rfc = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X_tr, yc_tr); c_rf = rfc.predict(X_te)
clf_table = pd.DataFrame([clf_metrics("MLP (Neural Network)", c_nn), clf_metrics("Logistic Regression", c_lg),
                          clf_metrics("Random Forest", c_rf)]).round(4)
print(clf_table.to_string(index=False))
print(classification_report(yc_te, c_nn, target_names=["Normal", "High-cost"]))
reg_table.to_csv("figures/test_regression_metrics.csv", index=False)
clf_table.to_csv("figures/test_classification_metrics.csv", index=False)

# ==============================================================================
# 7. Visualisations: confusion matrix, predicted vs actual, residuals

fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay(confusion_matrix(yc_te, c_nn), display_labels=["Normal", "High-cost"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("MLP classifier – confusion matrix (test)")
plt.tight_layout(); plt.savefig("figures/06_confusion_matrix.png", dpi=150); plt.close()

smk = X["smoker"].values[idx_test]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
ax[0].scatter(y_true[smk == 0], p_nn[smk == 0], alpha=.7, label="non-smoker")
ax[0].scatter(y_true[smk == 1], p_nn[smk == 1], alpha=.7, label="smoker", color="tab:red")
mx = max(y_true.max(), p_nn.max()); ax[0].plot([0, mx], [0, mx], "k--", lw=1, label="perfect prediction")
ax[0].set_xlabel("Actual charges"); ax[0].set_ylabel("Predicted charges"); ax[0].set_title("MLP regression – predicted vs actual (test)"); ax[0].legend()
ax[1].scatter(p_nn, y_true - p_nn, alpha=.7); ax[1].axhline(0, color="k", lw=1)
ax[1].set_xlabel("Predicted charges"); ax[1].set_ylabel("Residual (actual − predicted)"); ax[1].set_title("Residuals")
plt.tight_layout(); plt.savefig("figures/07_pred_vs_actual.png", dpi=150); plt.close()

# ==============================================================================
# 8. Prediction on a new customer

def predict_customer(age, sex, bmi, children, smoker, region):
    row = {"age": age, "sex": int(sex == "male"), "bmi": float(np.clip(bmi, lo, hi)), "children": children,
           "smoker": int(smoker == "yes")}
    for r in ["northeast", "northwest", "southeast", "southwest"]:
        row[f"region_{r}"] = int(region == r)
    xs = scaler.transform(pd.DataFrame([row])[FEATURES])
    charge = float(np.expm1(reg.predict(xs, verbose=0)[0, 0]))
    prob = float(clf.predict(xs, verbose=0)[0, 0])
    return charge, prob
print(predict_customer(45, "male", 31.0, 2, "yes", "southeast"))
print(predict_customer(25, "female", 22.0, 0, "no", "northwest"))

summary = {"threshold": THRESHOLD, "best_reg": [BEST_OPT, BEST_LR, BEST_BS], "best_clf": [BEST_OPT_C, BEST_LR_C, BEST_BS_C],
           "reg_epochs": len(h_reg.history["loss"]), "clf_epochs": len(h_clf.history["loss"]),
           "regression": reg_table.to_dict("records"), "classification": clf_table.to_dict("records"),
           "split": [len(idx_train), len(idx_val), len(idx_test)],
           "examples": [predict_customer(45, "male", 31.0, 2, "yes", "southeast"), predict_customer(25, "female", 22.0, 0, "no", "northwest")]}
json.dump(summary, open("figures/summary.json", "w", encoding="utf-8"), indent=2, default=float)

# ==============================================================================
# 9. Export the trained networks for the Vercel deployment
# TensorFlow is far larger than Vercel's 250 MB serverless-function limit, so the trained weights,
# the scaler parameters and the BMI clipping bounds are exported to a small JSON file.
# The Vercel API (`vercel_app/api/predict.py`) re-implements the forward pass with NumPy only.
# Dropout layers are skipped because dropout is switched off at inference time.

def dense_layers(model):
    out = []
    for layer in model.layers:
        if isinstance(layer, layers.Dense):
            W, b = layer.get_weights()
            out.append({"W": W.round(7).tolist(), "b": b.round(7).tolist(),
                        "activation": layer.get_config()["activation"]})
    return out

export = {
    "features": FEATURES,
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),
    "bmi_clip": [float(lo), float(hi)],
    "threshold": THRESHOLD,
    "regressor": dense_layers(reg),     # output = log(1 + charges)
    "classifier": dense_layers(clf),    # output = P(high-cost)
}
os.makedirs("vercel_app/api", exist_ok=True)
with open("vercel_app/api/model.json", "w", encoding="utf-8") as f:
    json.dump(export, f)
print("Saved vercel_app/api/model.json",
      f"({os.path.getsize('vercel_app/api/model.json') / 1024:.1f} KB)")

# Sanity check: the NumPy forward pass must give the same answers as Keras.
def numpy_forward(net, x):
    for L in net:
        x = x @ np.array(L["W"]) + np.array(L["b"])
        if L["activation"] == "relu":
            x = np.maximum(x, 0)
        elif L["activation"] == "sigmoid":
            x = 1 / (1 + np.exp(-x))
    return x
print("Max |Keras - NumPy| regression:",
      np.abs(numpy_forward(export["regressor"], X_te) - reg.predict(X_te, verbose=0)).max())
print("Max |Keras - NumPy| classification:",
      np.abs(numpy_forward(export["classifier"], X_te) - clf.predict(X_te, verbose=0)).max())
