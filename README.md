# BNPL Credit Risk Dashboard

Estimates how likely a Buy Now, Pay Later customer is to default, and shows which details drove each estimate.

[Live dashboard](https://bnpl-dashboard-quk85wuz7werjwk8jkkjsm.streamlit.app/) · Python, XGBoost, scikit-learn, Streamlit

![Dashboard](dashboard.png)

## 1. The problem

BNPL lenders approve small loans quickly. Two mistakes cost money: extending credit to someone who will default, and turning away someone who would have paid. A credit analyst needs a risk estimate they can question, not only a score.

**Question:** how well can default be predicted for an existing customer, and how much of that depends on repayment behaviour that is unknown at application?

## 2. The data

`dataset/BNPL_dataset.csv` has 10,345 customers and 17 columns covering income, credit score, purchase, instalments, repayment delays, missed payments and a default flag. 39.1% of customers defaulted.

That default rate is far higher than a real lender would accept, and several columns follow exact formulas. The dataset looks simulated, so the results show method rather than real-world performance.

## 3. Data cleaning

The file has no missing values or duplicate customers, so the work was deciding what the model should not see:

| Removed | Reason |
|---|---|
| `risk_score` | Exactly `340 − 0.4 × credit_score + 20 × missed_payments + 2 × repayment_delay_days`, floored at 0. It adds nothing new. |
| `customer_segment` | A risk label derived from other fields |
| `age`, `location` | Raise fairness concerns, and removing them does not reduce ROC-AUC |
| `transaction_date` | Day, month and year numbers have no clear link to risk |
| `user_id` | Identifier |

Employment type and product category are one-hot encoded. Training and the dashboard call the same `build_features` function, so they cannot prepare data differently.

## 4. Data validation

`bnpl/data.py` runs 16 checks before training and stops if any fail. They cover missing values, unique customers, valid categories, sensible ranges (for example, credit score from 300 to 850), and the two formulas found in the data.

## 5. Modelling

1. Hold out 20% of customers as a test set.
2. Compare six models with 5-fold cross-validation on the other 80%.
3. Choose a decision threshold from the training folds that catches about 80% of defaults.
4. Score the test set once.

<!-- RESULTS:START -->
| Model | ROC-AUC (5-fold mean ± SD) |
|---|---:|
| **XGBoost (used)** | 0.7624 ± 0.0080 |
| AdaBoost | 0.7609 ± 0.0081 |
| Gradient Boosting | 0.7605 ± 0.0054 |
| Random Forest | 0.7544 ± 0.0107 |
| Neural Network | 0.7504 ± 0.0090 |
| Logistic Regression | 0.7338 ± 0.0054 |

Held-out test set, 2,069 customers (39.1% default rate overall):

| Decision threshold | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| 0.50 (default) | 0.7779 | 0.726 | 0.775 | 0.422 | 0.546 |
| 0.37 (set for 80% recall) | 0.7779 | 0.633 | 0.519 | 0.804 | 0.631 |

Using only information known **before** the first repayment, the same model scores 0.7053 in cross-validation.
<!-- RESULTS:END -->

**What this means**

- XGBoost, AdaBoost and Gradient Boosting are within fold-to-fold noise of each other. XGBoost is used because it provides exact SHAP explanations.
- Lowering the threshold catches far more defaults, but about half of the flagged customers would have paid. The right balance depends on the cost of each mistake.
- Part of the signal comes from repayment behaviour (ROC-AUC falls from 0.76 to 0.71 without it), so this suits monitoring existing customers better than approving new ones.

## 6. The final product

A Streamlit dashboard where a user can:

- see portfolio figures and default patterns;
- enter a customer's details and get a default probability and risk band;
- see SHAP values showing how each detail raised or lowered that customer's risk.

It is a demonstration, not a lending tool.

## Run it

```bash
pip install -r requirements.txt
python -m bnpl.train        # validate, train, evaluate, refresh this README
streamlit run app.py
python -m pytest            # needs: pip install pytest
```

GitHub Actions repeats the validation, training and tests on every push.

```text
bnpl/data.py            loading, validation, features
bnpl/train.py           model comparison, threshold, evaluation
app.py                  dashboard
models/                 trained model
reports/metrics.json    every result shown above
tests/                  data, feature and dashboard tests
notebooks/              original exploration
```

## Limitations and next steps

- Confirm the method on real repayment data, with a split by date.
- Calibrate probabilities before using them to price or limit credit.
- Check error rates across customer groups.

**Author:** Agnes Jeni Makay · [LinkedIn](https://www.linkedin.com/in/agnes-makay) · [Portfolio](https://nesaugust.github.io/)
