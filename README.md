# Insurance Claim Prediction with Neural Networks

Two multilayer perceptrons (MLPs) built with TensorFlow/Keras that predict **how much an insurance customer will claim in a year** (regression) and **whether the customer will be a high-cost claim** (classification). The trained networks are deployed as a small web app on Vercel.

> Course project for **CSC-449 Neural Networks & Fuzzy Logic** (Complex Computing Problem, Finance domain), Bahria University, Karachi Campus.

**Live demo:** https://your-app.vercel.app <!-- replace with your Vercel URL -->

![Web app screenshot](figures/app_screenshot.png)
<!-- Replace figures/app_screenshot.png with a screenshot of your deployed app if you like. -->

---

## Table of contents

1. [What problem does this solve?](#1-what-problem-does-this-solve)
2. [Dataset](#2-dataset)
3. [Approach](#3-approach)
4. [Model architecture](#4-model-architecture)
5. [Results](#5-results)
6. [How the deployment works](#6-how-the-deployment-works)
7. [Repository structure](#7-repository-structure)
8. [Run it yourself](#8-run-it-yourself)
9. [Deploy to Vercel](#9-deploy-to-vercel)
10. [API reference](#10-api-reference)
11. [Limitations](#11-limitations)
12. [Possible improvements](#12-possible-improvements)
13. [Credits and disclaimer](#13-credits-and-disclaimer)

---

## 1. What problem does this solve?

An insurer sets premiums and keeps money in reserve based on how much it expects each customer to cost. This project answers two linked questions from six facts about a customer (age, sex, BMI, number of children, smoking status, region):

| Task | Question | Output |
|---|---|---|
| **Regression** | How much will this customer's claims cost in a year? | Predicted annual charges in US dollars |
| **Classification** | Is this customer in the most expensive quarter of customers? | Probability of being "high-cost" and a yes/no label |

## 2. Dataset

**Medical Cost Personal Datasets** (a.k.a. *Insurance Forecast by using Linear Regression*), Kaggle: <https://www.kaggle.com/datasets/mirichoi0218/insurance>. It originally comes from Brett Lantz's book *Machine Learning with R*. The file is included in this repository as [`data/insurance.csv`](data/insurance.csv).

- 1,338 US insurance customers, 6 input features, 1 target
- No missing values; 1 duplicate row

| Column | Type | Meaning |
|---|---|---|
| `age` | integer (18-64) | Age of the policy-holder |
| `sex` | male / female | Sex of the policy-holder |
| `bmi` | float | Body-mass index |
| `children` | integer (0-5) | Number of dependants covered |
| `smoker` | yes / no | Smoking status |
| `region` | 4 categories | US region: northeast, northwest, southeast, southwest |
| `charges` | float (USD) | Annual medical costs billed to the insurer (**regression target**) |

**Classification target (`high_cost`)** is derived: it is 1 when `charges` is above **$16,717**, the 75th percentile of the *training* charges, so 25 % of customers are labelled high-cost. `charges` is never used as an input.

**What the data show** (see [`figures/`](figures)):

- Smoking is by far the strongest cost driver (correlation 0.79 with charges). Smokers average about $32,000 versus about $8,400 for non-smokers.
- Age (0.30) and BMI (0.20) matter next; sex, children and region are weak.
- There is an **interaction**: BMI matters a lot for smokers but little for non-smokers. Linear models struggle with this; neural networks can learn it.
- Charges are heavily right-skewed (skewness 1.52).

<p align="center">
  <img src="figures/02_feature_relationships.png" width="90%" alt="Charges versus age, BMI and smoking status">
</p>

## 3. Approach

| Step | What was done | Why |
|---|---|---|
| Clean | Removed 1 duplicate row | A duplicate could appear in both training and test data and inflate the score |
| Outliers | Capped 9 BMI outliers to the IQR limits [13.67, 47.32]; kept high charges | Extreme BMIs are real people; high claims are exactly what must be predicted |
| Target transform | Trained the regressor on `log(1 + charges)` and converted back with `expm1` | Skewed targets let a few huge claims dominate the loss; the log scale stabilises training |
| Encode | `sex` and `smoker` as 0/1; `region` one-hot (4 columns) | Networks need numbers; region has no natural order |
| Split | 70 / 15 / 15 into train / validation / test (935 / 201 / 201), stratified on `smoker` | Smokers are ~20 % of customers but drive most cost, so every split needs the same share |
| Scale | `StandardScaler` fitted on the **training set only** | Equal feature scales speed up training; fitting on training data only avoids data leakage |
| Tune | Compared SGD (momentum 0.9), Adam and RMSProp at learning rates 0.01 and 0.001, then batch sizes 16 / 32 / 64, judged on the **validation** set | Optimizer and learning rate strongly affect where training ends up |
| Regularise | L2 weight penalty (1e-4), dropout, early stopping (patience 30, best weights restored) | Only ~935 training rows, so overfitting is the main risk |
| Evaluate | One run on the held-out **test** set, compared with Linear/Logistic Regression and Random Forest | A baseline shows whether the neural network adds value |

All random seeds are fixed (42), but results can differ slightly between computers and TensorFlow versions.

## 4. Model architecture

Both networks have 9 inputs: age, sex, BMI, children, smoker and four region columns.

| | Regression MLP | Classification MLP |
|---|---|---|
| Hidden layers | Dense 64, Dense 32, Dense 16 (ReLU) | Dense 32, Dense 16 (ReLU) |
| Regularisation | L2 on the first two layers, Dropout 0.1 | L2 on both hidden layers, Dropout 0.2 |
| Output | 1 neuron, linear (`log(1 + charges)`) | 1 neuron, sigmoid (probability of high-cost) |
| Loss | Mean squared error | Binary cross-entropy |
| Parameters | 3,265 | 865 |

The networks are small on purpose: with under 1,000 training rows a larger model would memorise noise.

## 5. Results

Test set: 201 customers never used for training or tuning.

**Regression (annual charges)**

| Model | RMSE ($) | MAE ($) | R² |
|---|---|---|---|
| **MLP (neural network)** | 4,827 | 2,461 | **0.849** |
| Linear Regression | 5,727 | 3,900 | 0.787 |
| Random Forest | 4,381 | 2,439 | 0.876 |

**Classification (high-cost customer)**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **MLP (neural network)** | 0.935 | 0.923 | 0.783 | **0.847** |
| Logistic Regression | 0.925 | 0.878 | 0.783 | 0.828 |
| Random Forest | 0.940 | 0.947 | 0.783 | 0.857 |

**Takeaways**

- The MLP clearly beats the linear baselines: its typical error is about $2,460 instead of $3,900, because it learns the smoker x BMI interaction.
- A Random Forest is slightly better. That is common on small tabular datasets with sharp threshold rules; neural networks gain most on large or unstructured data.
- All three classifiers find the same share of high-cost customers (recall 0.78). The ones they miss are mostly non-smokers with unexpectedly large bills that the six features cannot explain.

<p align="center">
  <img src="figures/05_training_curves.png" width="95%" alt="Training and validation curves">
</p>
<p align="center">
  <img src="figures/07_pred_vs_actual.png" width="80%" alt="Predicted versus actual charges and residuals">
</p>

More plots and result tables are in [`figures/`](figures): charge distribution, correlation heatmap, optimizer experiments, confusion matrix, and CSV/JSON metrics.

## 6. How the deployment works

Vercel runs Python code as serverless functions with a **250 MB size limit**, and TensorFlow alone is larger than that. A trained neural network is only numbers (weights and biases), and making a prediction is just matrix multiplication plus activation functions. So:

1. After training, `insurance_nn.py` exports every layer's weights, the scaler's mean and standard deviation, the BMI limits and the high-cost threshold to `vercel_app/api/model.json` (about 90 KB).
2. `vercel_app/api/predict.py` repeats the forward pass with **NumPy only**. Dropout is skipped because it is only active during training.
3. The script checks that NumPy and Keras agree on the whole test set. The largest difference is about 0.000001, so the deployed model is the same model.

```
Browser (index.html)  --POST JSON-->  /api/predict (Vercel function)
      ^                                  |  validate -> encode -> scale
      |                                  |  NumPy forward pass of both networks
      +------ charges + probability <----+  (weights read from model.json)
```

## 7. Repository structure

```
.
├── data/
│   └── insurance.csv            # the dataset
├── insurance_nn.py              # full pipeline: explore, preprocess, train, tune, evaluate, export
├── run_local.py                 # runs the web app on your computer
├── requirements.txt             # Python packages for training
├── figures/                     # plots, experiment tables, metrics (created by insurance_nn.py)
├── models/                      # saved Keras models and preprocessing (created by insurance_nn.py)
└── vercel_app/                  # the only folder deployed to Vercel
    ├── index.html               # web page: form and results
    ├── pyproject.toml           # tells Vercel the Python entrypoint (api.predict:app) and dependencies
    ├── vercel.json              # minimal Vercel config
    ├── requirements.txt         # only "numpy"
    └── api/
        ├── predict.py           # Python function: POST /api/predict (WSGI `app`), also serves the page
        └── model.json           # exported weights (created by insurance_nn.py)
```

## 8. Run it yourself

**Requirements:** Python 3.11 or newer (64-bit). TensorFlow is a large download.

```bash
# 1. get the code
git clone https://github.com/YOUR-USERNAME/insurance-nn-ccp.git
cd insurance-nn-ccp

# 2. create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell)
# source .venv/bin/activate     # macOS / Linux

# 3. install packages
pip install -r requirements.txt

# 4. train, evaluate and export (about 5-10 minutes on a laptop CPU)
python insurance_nn.py

# 5. test the web app locally
python run_local.py             # open http://localhost:8000
```

Step 4 prints every result in the terminal and writes the plots to `figures/`, the models to `models/`, and the deployment weights to `vercel_app/api/model.json`. The repository already contains these outputs, so you can skip step 4 and go straight to step 5.

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

## 9. Deploy to Vercel

1. Push this repository to GitHub (make sure `vercel_app/api/model.json` is committed).
2. On [vercel.com](https://vercel.com) choose **Add New, Project** and import the repository.
3. Set **Root Directory** to `vercel_app` and **Framework Preset** to **Other**. Leave build settings empty.
4. Click **Deploy**.

Alternatively, with the Vercel CLI:

```bash
npm install -g vercel
cd vercel_app
vercel --prod
```

If you retrain the model, commit the new `vercel_app/api/model.json` and push; Vercel redeploys automatically.

**Troubleshooting:** if the build fails with `PYTHON_ENTRYPOINT_NOT_FOUND`, check that Root Directory is `vercel_app` and that `vercel_app/pyproject.toml` is committed; it contains `[tool.vercel] entrypoint = "api.predict:app"`.

## 10. API reference

`POST /api/predict` with a JSON body:

```json
{ "age": 45, "sex": "male", "bmi": 31.0, "children": 2, "smoker": "yes", "region": "southeast" }
```

| Field | Allowed values |
|---|---|
| `age` | integer, 18 to 100 |
| `sex` | `"male"` or `"female"` |
| `bmi` | number, 10 to 70 |
| `children` | integer, 0 to 10 |
| `smoker` | `"yes"` or `"no"` |
| `region` | `"northeast"`, `"northwest"`, `"southeast"`, `"southwest"` |

Response:

```json
{
  "predicted_charges": 33707.57,
  "high_cost_probability": 0.9994,
  "high_cost": true,
  "threshold": 16717.01
}
```

Invalid input returns HTTP 400 with `{"error": "..."}`. `GET /api/predict` returns a short status message.

Example call:

```bash
curl -X POST https://your-app.vercel.app/api/predict \
  -H "Content-Type: application/json" \
  -d '{"age":25,"sex":"female","bmi":22,"children":0,"smoker":"no","region":"northwest"}'
```

(Exact numbers depend on your training run.)

## 11. Limitations

- Small dataset (1,337 rows after cleaning); results come from a single train/validation/test split.
- The data describe US customers and contain no medical or claims history, so some large bills cannot be predicted by any model built on these six features.
- The classifier misses about one in five high-cost customers (recall about 0.78).
- The inputs include sex and region, which would need a fairness review before any real-world use.

## 12. Possible improvements

- Add medical-history and previous-claims features.
- Use class weights or a lower decision threshold to raise recall.
- k-fold cross-validation and several random seeds for more reliable estimates.
- Systematic hyper-parameter search (neurons, dropout, L2, learning-rate schedules).
- Ensemble the MLP with a Random Forest.

## 13. Credits and disclaimer

- Dataset: Choi, M. (2018). *Medical Cost Personal Datasets*. Kaggle. Originally from Lantz, B., *Machine Learning with R*.
- Built with TensorFlow/Keras, scikit-learn, pandas, NumPy, matplotlib and seaborn.
- **Author:** Aimen Abdullah, Bahria University, Karachi Campus.

This is an educational project. Its predictions are for demonstration only and must not be used to set real insurance prices or to make decisions about real people.
