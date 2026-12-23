# Employee Attrition: Who Is Likely to Leave?

A tool that ranks employees by their risk of leaving, so HR can focus a limited retention budget on the right people.

**Result:** reviewing the 20% of employees with the highest predicted risk finds **62% of the people who left**, about three times better than picking at random.

![Capture curve](images/capture_curve.png)

*Left: share of leavers found as HR reviews more employees. Right: how many times better than random. Measured on 294 employees the model had not seen.*

## Approach

1. **Data:** [IBM HR Analytics](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset), a fictional dataset of 1,470 employees, 16% of whom left.
2. **Risk model:** eight models compared with 5-fold cross-validation, from logistic regression to XGBoost. They are judged by the share of leavers found, not by accuracy.
3. **Model choice:** the best models were nearly tied, so I chose the simplest. **Post-Lasso** keeps 25 of 48 features.
4. **Calibration:** raw scores are converted into realistic probabilities.
5. **Segments:** K-means groups employees into three profiles, to guide what HR talks to them about.
6. **Offer strategy:** a rule for when a retention offer is worth its cost.

## Key findings

![Who leaves](images/who_leaves.png)

- **Overtime is the strongest signal:** 31% of employees who work overtime left, against 10% of the rest.
- **Three employee segments:**

| Segment | Employees | Attrition |
|---|---|---|
| Junior, long commute (about 21 miles) | 335 | 23.6% |
| Junior, short commute | 860 | 15.6% |
| Senior, high pay, long tenure | 275 | 8.7% |

- **A simple scorecard is hard to beat.** A baseline with eight intuitive features also found 62% of leavers on the test set, although the model was about 12 points ahead in cross-validation. With only 47 leavers in the test set, the two cannot be separated.

## Limitations

- **Prediction, not cause.** Overtime predicts leaving, but the data cannot show that cutting it would keep people. The project recommends a randomized pilot to measure that.
- **One snapshot in time.** Some answers may have been recorded close to the decision to leave, so real-world results would probably be weaker.
- **Fairness.** The model uses age, gender and marital status. These should be reviewed or removed before any real use.
- **Offer costs and success rates are assumptions,** because they are not in the data.

## Repo structure

```
├── notebooks/
│   ├── 01_data_exploration.ipynb     data quality and who leaves
│   ├── 02_risk_model.ipynb           compare, choose, test and calibrate the model
│   ├── 03_employee_segments.ipynb    group employees into profiles
│   └── 04_retention_decision.ipynb   decide when an offer is worth making
├── src/                              shared data and modeling code
├── data/                             data source
└── images/                           figures used in this README
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

Run the notebooks in order. The data downloads automatically, and everything runs on a laptop in a few minutes.

---

*Team project for Data Science for Business (machine learning), Duke University, Fall 2026.*
