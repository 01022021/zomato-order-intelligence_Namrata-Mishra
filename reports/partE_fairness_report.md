# Part E - Responsible AI Fairness Analysis

Cancellation threshold: 0.11
Test records: 2392
Actual cancellations: 157

## Fairness metrics by city

     city  total_orders  actual_cancellations  flagged_orders  selection_rate      TPR      FPR  precision  TP  FP  TN  FN  selection_ratio_min_max selection_ratio_flag
Bengaluru           518                    33              77        0.148649 0.363636 0.134021   0.155844  12  65 420  21                 0.563077     FLAG: below 0.80
    Delhi           450                    25              60        0.133333 0.560000 0.108235   0.233333  14  46 379  11                 0.563077     FLAG: below 0.80
Hyderabad           426                    29              53        0.124413 0.517241 0.095718   0.283019  15  38 359  14                 0.563077     FLAG: below 0.80
   Mumbai           525                    29             116        0.220952 0.689655 0.193548   0.172414  20  96 400   9                 0.563077     FLAG: below 0.80
     Pune           473                    41              66        0.139535 0.439024 0.111111   0.272727  18  48 384  23                 0.563077     FLAG: below 0.80

## Group fairness measures

- Demographic parity difference: 0.0965
- Equal opportunity difference: 0.3260
- Selection ratio (minimum / maximum): 0.5631
- Selection ratio below 0.80: Yes

## Interpretation and limitations

Demographic parity difference measures the gap between the highest and lowest city selection rates.

Equal opportunity difference measures the gap between the highest and lowest city true-positive rates.

A selection ratio below 0.80 is a warning signal for further review, not proof of discrimination.

City-level cancellation counts are relatively small, so TPR and precision can vary substantially. Results should be interpreted with sample sizes and uncertainty in mind.

Mitigation should begin with checking data quality, feature behavior and operational differences across cities. Any threshold adjustment must be validated for its effect on false positives, missed cancellations and customer experience. Human review should remain available for consequential decisions.

The model should not automatically deny refunds or penalize customers based solely on a cancellation-risk prediction.