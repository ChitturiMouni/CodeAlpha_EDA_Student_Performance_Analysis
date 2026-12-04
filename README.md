# EDA – Student Performance Analysis

## Project objective
Explore student academic-performance data, identify patterns, check data quality, and test statistical assumptions.

## Dataset
`data/student_performance.csv` contains 1,000 generated sample student records. It is synthetic demonstration data, not real student records or an official institutional dataset.

## Questions investigated
1. Is study time associated with average academic scores?
2. Do students who completed test preparation score higher?
3. Is attendance associated with academic performance?
4. Which subject has the highest average score?
5. Are there missing values, duplicates, or unusual score values?

## EDA coverage
- Dataset shape, sample rows, data types, and unique values
- Missing-value and duplicate checks
- Score-range validation
- Descriptive statistics
- Pearson correlation test for study hours and average score
- Welch independent t-test for test-preparation groups
- IQR-based potential outlier screening
- Visual exploration using Matplotlib and Seaborn

## Setup and run
```bash
pip install -r requirements.txt
python eda_analysis.py
```
Charts, CSV summaries, and cleaned data are saved in `outputs/`.

## Important note
The dataset is synthetic and designed for learning. Statistical findings are examples from this generated dataset and must not be presented as conclusions about real students.

## Repository name
`CodeAlpha_EDA_Student_Performance_Analysis`
