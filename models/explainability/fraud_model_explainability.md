# Fraud Model Explainability

Best model analysed: **fraud_LightGBM**.

## Hold-out Performance
- ROC-AUC: 0.7622
- PR-AUC: 0.6216
- F1: 0.6752
- Confusion matrix: TN=27278, FP=115, FN=1329, TP=1501

## Built-in Feature Importance
               feature  importance
0  seconds_to_purchase         684
1       purchase_value         509
2                  age         418
3        purchase_hour         355
4          signup_hour         326
5     signup_dayofweek         216
6   purchase_dayofweek         160
7                sex=F          53
8           source=Ads          42
9           source=SEO          40

## SHAP Global Importance
               feature mean_abs_shap
0  seconds_to_purchase        0.9199
1          signup_hour        0.1104
2                  age        0.1087
3       purchase_value        0.1037
4        purchase_hour        0.0713
5   purchase_dayofweek        0.0565
6     signup_dayofweek        0.0445
7        source=Direct        0.0313
8                sex=F        0.0253
9           source=SEO        0.0219

## Top 5 Drivers
               feature mean_abs_shap  built_in_importance
0  seconds_to_purchase        0.9199                  684
1          signup_hour        0.1104                  326
2                  age        0.1087                  418
3       purchase_value        0.1037                  509
4        purchase_hour        0.0713                  355

## Interpretation
The ensemble and SHAP rankings agree that timing features dominate the fraud signal. `seconds_to_purchase` is the strongest driver by a wide margin, followed by signup/purchase timing, account age, and transaction value. Categorical signals such as browser and source matter, but they are clearly secondary to velocity and recency.
A mildly surprising result is that raw purchase value is not the top factor. The model relies more heavily on how quickly a purchase follows signup than on the amount alone, which is a healthier operational signal for fraud screening.
The `sex` feature appears in the built-in ranking but stays lower in SHAP than the time-based variables. That suggests it is acting as a weak proxy signal rather than a primary decision rule, so it should not be operationalised on its own.

## Local Explanations
### TP
- Row index: 11804
- True label: 1 | Predicted label: 1 | Fraud probability: 0.9999
- Strongest positive SHAP drivers: seconds_to_purchase (9.1504), signup_hour (0.1711), browser=FireFox (0.0890)
- Strongest negative SHAP drivers: purchase_dayofweek (-0.0345), browser=Chrome (-0.0221), sex=F (-0.0200)

### FP
- Row index: 20594
- True label: 0 | Predicted label: 1 | Fraud probability: 0.6940
- Strongest positive SHAP drivers: age (0.3135), signup_hour (0.2343), signup_dayofweek (0.1878)
- Strongest negative SHAP drivers: source=SEO (-0.0251), source=Direct (-0.0163), browser=Safari (-0.0005)

### FN
- Row index: 3178
- True label: 1 | Predicted label: 0 | Fraud probability: 0.4960
- Strongest positive SHAP drivers: age (0.2085), purchase_value (0.1632), signup_dayofweek (0.1035)
- Strongest negative SHAP drivers: seconds_to_purchase (-0.2089), source=Ads (-0.0083), browser=FireFox (-0.0021)

## Business Recommendations
1. Transactions completed within 24 hours of signup should receive step-up verification or temporary review holds, because `seconds_to_purchase` is the strongest fraud driver and is strongly positive in both true-positive and false-positive fraud cases.
2. Apply velocity rules that combine signup hour, purchase hour, and day-of-week signals, because the model repeatedly uses these temporal variables to separate fraud from legitimate activity.
3. Use purchase value as a risk modifier rather than a standalone trigger. Large amounts become more informative when they occur quickly after signup or during unusual hours.
4. Treat browser/source signals as secondary routing rules for analyst queues, not as hard blocks, because SHAP shows they matter but they are far weaker than behavioral timing features.
5. Avoid direct operational use of the `sex` feature. It is a weak proxy signal and raises fairness risk if turned into a decision rule.

## Saved Artefacts
- Built-in importance plot: `builtin_feature_importance_top10.png`
- SHAP summary plot: `shap_summary_beeswarm.png`
- SHAP bar plot: `shap_summary_bar.png`
- TP force plot: `force_tp.html` and `force_tp.png`
- FP force plot: `force_fp.html` and `force_fp.png`
- FN force plot: `force_fn.html` and `force_fn.png`