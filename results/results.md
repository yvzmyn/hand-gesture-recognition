| Model | Config | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Time / image (ms) |
|---|---|---|---|---|---|---|
| M1 | raw pixels + k-NN | 0.830 | 0.845 | 0.837 | 0.823 | 26.23 |
| M2 | raw pixels + SVM | 0.912 | 0.911 | 0.912 | 0.911 | 4.44 |
| M3 | HOG + k-NN | 0.925 | 0.925 | 0.926 | 0.924 | 2.61 |
| M4 | HOG + SVM | 0.968 | 0.966 | 0.968 | 0.967 | 1.33 |
