# Model Selection Summary

## Selection Rule
PR-AUC is the primary comparison metric because the fraud classes are highly imbalanced. If the best model is within 0.01 PR-AUC of Logistic Regression, the more interpretable Logistic Regression model is preferred.

## creditcard

```text
   dataset              model  cv_pr_auc_mean  cv_pr_auc_std  cv_f1_mean  cv_f1_std  cv_roc_auc_mean  cv_roc_auc_std  test_pr_auc  test_f1  test_roc_auc    tn   fp  fn  tp
creditcard           LightGBM        0.827851       0.014718    0.856503   0.008681         0.972980        0.015270     0.855842 0.837696      0.968220 56851   13  18  80
creditcard LogisticRegression        0.757136       0.052096    0.117468   0.006178         0.982484        0.010168     0.718971 0.114358      0.972083 55478 1386   8  90
```

Selected model: **LightGBM**. LightGBM is selected because it delivers materially better PR-AUC and F1 than Logistic Regression, which justifies the lower interpretability.

## fraud

```text
dataset              model  cv_pr_auc_mean  cv_pr_auc_std  cv_f1_mean  cv_f1_std  cv_roc_auc_mean  cv_roc_auc_std  test_pr_auc  test_f1  test_roc_auc    tn   fp   fn   tp
  fraud           LightGBM        0.633843       0.005814    0.695698   0.005077         0.774348        0.003630     0.621593 0.675214      0.762158 27278  115 1329 1501
  fraud LogisticRegression        0.439280       0.013508    0.273770   0.003577         0.758799        0.005724     0.439901 0.267757      0.750956 17517 9876  866 1964
```

Selected model: **LightGBM**. LightGBM is selected because it delivers materially better PR-AUC and F1 than Logistic Regression, which justifies the lower interpretability.
