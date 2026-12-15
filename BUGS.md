# Bug Fix Report

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | apply_threshold | Probability equal to threshold is classified as 0 | Used `>` instead of `>=` | Changed to `>=` | Boundary-value pytest |
| 2 | encode_labels | Labels with uppercase letters or extra spaces cause KeyError | Direct dictionary lookup without normalization | Applied strip() and lower() | Case and whitespace pytest |
| 3 | split_and_scale | Data leakage occurs during scaling | Scaler fitted before train-test split | Split first and fit scaler only on training data | Compared scaler mean with training data mean |
| 4 | confusion_counts | False positives, false negatives, true positives and true negatives are counted incorrectly | Incorrect conditional branches and counters | Corrected all four classification cases | Expected confusion-count pytest |
| 5 | precision_recall | Zero denominator causes ZeroDivisionError | No zero-denominator handling | Return 0.0 when denominator is zero | Zero-division pytest |
| 6 | f1 | Incorrect F1 score is calculated | Arithmetic mean used instead of harmonic mean | Implemented harmonic mean formula | F1 calculation pytest |