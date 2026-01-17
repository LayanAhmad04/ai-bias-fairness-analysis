# Detecting Bias in Machine Learning Models

## Project Overview
This project demonstrates how to **detect and analyze bias in machine learning models** using the Adult Income dataset.  
The goal is to measure whether a classifier treats different groups of people fairly, focusing on **sensitive attributes** such as gender and age.  

The project highlights the importance of **responsible AI**, **ethical considerations**, and **explainable metrics** in real-world AI applications.

---

## What This Project Does
1. Trains a **Logistic Regression model** to predict whether an individual's income is above \$50K/year.
2. Performs **bias and fairness analysis** using:
   - **Selection Rate:** the proportion of positive predictions per group.
   - **False Negative Rate (FNR):** the proportion of actual positives incorrectly predicted as negative.
3. Compares these metrics across sensitive groups (gender and age) to detect disparities.
4. Provides an **interactive Streamlit web app** to visualize fairness metrics and ethical considerations.

---

## Key Learnings
- **Bias detection:** Learned how to quantify disparities between different demographic groups.
- **Responsible AI:** Understood how models can unintentionally favor or penalize certain groups.
- **Explainability:** Interpreted metrics in a way that is clear and actionable for stakeholders.
- **Practical ML pipeline:** Built a full workflow from data preprocessing to model training, evaluation, and visualization.
- **Interactive UI:** Used Streamlit to make insights accessible and interactive.

---

## Dataset
The project uses the **[Adult Income dataset](https://archive.ics.uci.edu/ml/datasets/adult)** from the UCI Machine Learning Repository.  

- **Target variable:** `income` (>50K or <=50K)  
- **Sensitive features:** `sex`, `age`  

---

## How to Run This Project

### 1️⃣ Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/ai-bias-fairness-analysis.git
cd ai-bias-fairness-analysis
```
### 2️⃣ Set up the Python environment
```bash
python -m venv venv
venv\Scripts\activate
```
### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```
### 4️⃣ Train the model
```bash
python src/train_model.py
```
### 5️⃣ Run bias analysis
```bash
python src/bias_analysis.py
```
### 6️⃣ Run the Streamlit UI
```bash
streamlit run app.py
```


## Skills DemonstratedData preprocessing and feature encoding
- Logistic Regression modeling
- Fairness analysis with fairlearn
- Visualizing metrics with matplotlib and Streamlit
- Ethical reasoning in AI systems
- Python project structure and reproducibility


## References

- [Adult Income Dataset](https://archive.ics.uci.edu/ml/datasets/adult)  
- [Fairlearn Documentation](https://fairlearn.org/)  
- [Scikit-learn Logistic Regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)  
- [Streamlit Documentation](https://docs.streamlit.io/)
