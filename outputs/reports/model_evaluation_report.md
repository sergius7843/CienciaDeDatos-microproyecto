# Model Evaluation Report

The academic-risk class is `1`. For this reason, recall and F1-score for class 1 are emphasized.

## Comparative Metrics

| model               |   accuracy |   precision_risk |   recall_risk |   f1_risk |   roc_auc |
|:--------------------|-----------:|-----------------:|--------------:|----------:|----------:|
| Random Forest       |   0.911392 |         0.851852 |      0.884615 |  0.867925 |  0.96299  |
| Logistic Regression |   0.886076 |         0.814815 |      0.846154 |  0.830189 |  0.974601 |
| Decision Tree       |   0.873418 |         0.785714 |      0.846154 |  0.814815 |  0.878084 |

## Selected Model

The selected model is **Random Forest** because it obtained the strongest F1-score for the risk class.
This criterion balances correct identification of students who may require support with false positives.

## Classification Reports

### Logistic Regression

```text
              precision    recall  f1-score   support

           0       0.92      0.91      0.91        53
           1       0.81      0.85      0.83        26

    accuracy                           0.89        79
   macro avg       0.87      0.88      0.87        79
weighted avg       0.89      0.89      0.89        79

```

### Decision Tree

```text
              precision    recall  f1-score   support

           0       0.92      0.89      0.90        53
           1       0.79      0.85      0.81        26

    accuracy                           0.87        79
   macro avg       0.85      0.87      0.86        79
weighted avg       0.88      0.87      0.87        79

```

### Random Forest

```text
              precision    recall  f1-score   support

           0       0.94      0.92      0.93        53
           1       0.85      0.88      0.87        26

    accuracy                           0.91        79
   macro avg       0.90      0.90      0.90        79
weighted avg       0.91      0.91      0.91        79

```
