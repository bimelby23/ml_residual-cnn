
# ============================================================
# Machine Learning Pipeline - Student Performance Dataset
# Kelompok 3
#
# Dataset:
# Student_performance_data_.csv
#
# Pipeline sesuai tugas:
# Proses 1:
# 1. Cek missing value
# 2. Transformasi MinMaxScaler
# 3. Ekstraksi Fitur (PCA)
# 4. Imbalanced Data (Random Under Sampling)
# 5. Metode Klasifikasi (1 model)
#
# Proses 2:
# 1. Cek missing value
# 2. Transformasi MinMaxScaler
# 3. Metode Klasifikasi (2 model)
#
# Proses 3:
# 1. Cek missing value
# 2. Transformasi MinMaxScaler
# 3. Ekstraksi Fitur (PCA)
# 4. Metode Klasifikasi (1 model)
#
# Proses 4:
# 1. Cek missing value
# 2. Transformasi MinMaxScaler
# 3. Imbalanced Data (Random Under Sampling)
# 4. Metode Klasifikasi (1 model)
#
# ============================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from imblearn.under_sampling import RandomUnderSampler

# ------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------
data_path = "Student_performance_data_.csv"
df = pd.read_csv(data_path)

print("Jumlah data awal:", df.shape)
print("\nInformasi dataset:")
print(df.info())

# ------------------------------------------------------------
# 2. CEK & TANGANI MISSING VALUE
# ------------------------------------------------------------
print("\nJumlah missing value per kolom:")
print(df.isnull().sum())

# Strategy:
# - Numerik  : diisi dengan median
# - Kategori : diisi dengan modus
for col in df.columns:
    if df[col].dtype in ["int64", "float64"]:
        df[col].fillna(df[col].median(), inplace=True)
    else:
        df[col].fillna(df[col].mode()[0], inplace=True)

# ------------------------------------------------------------
# 3. ENCODING DATA KATEGORIK
# ------------------------------------------------------------
label_encoders = {}
for col in df.columns:
    if df[col].dtype == "object":
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

# ------------------------------------------------------------
# 4. PENENTUAN TARGET
# ------------------------------------------------------------
# Jika ada kolom 'Performance', gunakan sebagai target
# Jika tidak, gunakan kolom terakhir sebagai target
if "Performance" in df.columns:
    target_col = "Performance"
else:
    target_col = df.columns[-1]

X = df.drop(columns=[target_col])
y = df[target_col]

print("\nTarget yang digunakan:", target_col)
print("Distribusi kelas:")
print(y.value_counts())

# ------------------------------------------------------------
# 5. SPLIT DATA
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------------------------------------
# 6. TRANSFORMASI MINMAX SCALER
# ------------------------------------------------------------
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================
# PROSES 1
# MinMaxScaler + PCA + RUS + 1 Klasifikasi (Logistic Regression)
# ============================================================
print("\n================ PROSES 1 ================")

pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

rus = RandomUnderSampler(random_state=42)
X_train_rus, y_train_rus = rus.fit_resample(X_train_pca, y_train)

model_p1 = LogisticRegression(max_iter=1000, random_state=42)
model_p1.fit(X_train_rus, y_train_rus)

y_pred_p1 = model_p1.predict(X_test_pca)

print("Accuracy:", accuracy_score(y_test, y_pred_p1))
print(classification_report(y_test, y_pred_p1))
print(confusion_matrix(y_test, y_pred_p1))

# ============================================================
# PROSES 2
# MinMaxScaler + 2 Klasifikasi
# Logistic Regression & Random Forest
# ============================================================
print("\n================ PROSES 2 ================")

# Model 1: Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

print("\nLogistic Regression")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))

# Model 2: Random Forest
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)

print("\nRandom Forest")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))

# ============================================================
# PROSES 3
# MinMaxScaler + PCA + 1 Klasifikasi (SVM)
# ============================================================
print("\n================ PROSES 3 ================")

pca_p3 = PCA(n_components=0.95, random_state=42)
X_train_p3 = pca_p3.fit_transform(X_train_scaled)
X_test_p3 = pca_p3.transform(X_test_scaled)

svm = SVC(kernel="rbf", random_state=42)
svm.fit(X_train_p3, y_train)
y_pred_svm = svm.predict(X_test_p3)

print("Accuracy:", accuracy_score(y_test, y_pred_svm))
print(classification_report(y_test, y_pred_svm))

# ============================================================
# PROSES 4
# MinMaxScaler + RUS + 1 Klasifikasi (Random Forest)
# ============================================================
print("\n================ PROSES 4 ================")

rus_p4 = RandomUnderSampler(random_state=42)
X_train_p4, y_train_p4 = rus_p4.fit_resample(X_train_scaled, y_train)

rf_p4 = RandomForestClassifier(n_estimators=200, random_state=42)
rf_p4.fit(X_train_p4, y_train_p4)
y_pred_p4 = rf_p4.predict(X_test_scaled)

print("Accuracy:", accuracy_score(y_test, y_pred_p4))
print(classification_report(y_test, y_pred_p4))

print("\nPipeline selesai dijalankan.")
