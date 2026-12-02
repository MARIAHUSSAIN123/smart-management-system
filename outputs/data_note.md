# Data Note - SmartFactory Assistant (Stage 1)

Source: AI4I 2020 Predictive Maintenance (UCI), synthetic data.
Target: Machine failure
Split: stratified 70/15/15, scaler sirf train par fit.

## Log
Loaded sensor data: 10000 rows, 12 columns. Target = 'Machine failure'
Missing values: 0
Duplicate rows removed: 0
Non-positive values per numeric column:
Air temperature          0
Process temperature      0
Rotational speed         0
Torque                   0
Tool wear              120
Rows after invalid-value filter: 10000
Merged with machine_info.csv on 'Type'. Shape: (10000, 15)
EDA plots saved: 4 files in outputs/plots/
Outliers in Air temperature: 0
Outliers in Process temperature: 0
Outliers in Rotational speed: 418
Outliers in Torque: 69
Outliers in Tool wear: 0
Decision: outliers KEEP kiye, kyunki failures khud extreme values hote hain. Remove karne se signal khatam ho jaata.

Descriptive statistics:
       Air temperature  Process temperature  Rotational speed    Torque  Tool wear
count          10000.0             10000.00          10000.00  10000.00   10000.00
mean             300.0               310.01           1538.78     39.99     107.95
std                2.0                 1.48            179.28      9.97      63.65
min              295.3               305.70           1168.00      3.80       0.00
25%              298.3               308.80           1423.00     33.20      53.00
50%              300.1               310.10           1503.00     40.10     108.00
75%              301.5               311.10           1612.00     46.80     162.00
max              304.5               313.80           2886.00     76.60     253.00

Correlation with target:
Air temperature        0.083
Process temperature    0.036
Rotational speed      -0.044
Torque                 0.191
Tool wear              0.105
Machine failure        1.000
Welch t-test (Torque: failed vs normal): t=11.781, p=3.636e-27
Result: p < 0.05, difference significant hai
train: shape (6999, 17), failures = 237
val: shape (1501, 17), failures = 51
test: shape (1500, 17), failures = 51

## Assumptions
- Failure-mode columns (TWF, HDF, PWF, OSF, RNF) remove kiye: ye answer leak karte hain.
- Outliers keep kiye.

## Limitations
- AI4I synthetic hai, failures rare hain (~3.4%), class imbalance zyada hai.
- Sensor data aur product images alag factories se hain.
