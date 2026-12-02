# SmartFactory Assistant

Ek AI assistant jo machine ke sensor data, product photo aur maintenance note se
ye batata hai ke kya ho raha hai, kya ho sakta hai, kyun, aur kya karna chahiye.
Final faisla supervisor karta hai (APPROVE / REJECT / MODIFY).

## Problem
Machine achanak kharab hoti hai, aur defective product customer tak pahunch jata hai.

## Solution (4 modalities)
- Sensor data: RandomForest (best), Logistic Regression aur ANN se compare kiya
- Product image: MobileNetV2 transfer learning, OK / Defective + confidence
- Maintenance note: TF-IDF + Logistic Regression, urgency + machine ID + issue
- SOP PDF: RAG (FAISS + Gemini), jawab source page ke saath
- 4 agents: Vision, Predictive, Knowledge, Decision

## Results
| Model | Test F1 | Test Recall | ROC-AUC |
|---|---|---|---|
| RandomForest (best) | 0.907 | 0.863 | 0.987 |
| LogisticRegression | 0.297 | 0.922 | 0.943 |
| ANN | 0.066 | 1.000 | 0.500 |

Confusion matrix (RandomForest, test): TN 1447, FP 2, FN 7, TP 44.

## Error analysis
RandomForest ki 7 missed failures zyadatar tool wear wali thi, jahan torque normal tha.
Model torque par zyada depend karta hai.

## Limitations (imandari se)
- AI4I dataset synthetic hai, failures sirf ~3.4% hain.
- Product images aur maintenance notes practice ke liye synthetic hain. Real factory
  par accuracy alag ho sakti hai.
- ANN tabular data par kaam nahi kiya, isliye RandomForest chuna gaya.
- Sensor data aur images alag factories se hain (ye demo ka assumption hai).

## Kaise chalayein
1. `setup_data.py` chalayein (data banata hai)
2. `stage1_data.py` chalayein (cleaning, EDA, split)
3. Notebook ke Stage 2, 3, 4, 5 cells chalayein
4. Gemini API key Colab Secrets mein `GEMINI_API_KEY` naam se rakhein
