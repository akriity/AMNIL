# ============================================================================
# CELL 1: Import Libraries
# ============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (10, 6)

print("All libraries imported successfully!")

# ============================================================================
# CELL 2: Load the Titanic Dataset
# ============================================================================
# Load Titanic dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print("Dataset loaded successfully!")
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\nFirst 5 rows:")
df.head()

# ============================================================================
# CELL 3: Basic Data Exploration
# ============================================================================
# Basic information about the dataset
print("Dataset Info:")
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print("\nData types:")
print(df.dtypes)
print("\nMissing values:")
print(df.isnull().sum())
print("\nSurvival rate:")
print(df['Survived'].value_counts(normalize=True))

# ============================================================================
# CELL 4: Exploratory Data Analysis - Visualizations
# ============================================================================
# Create visualizations
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Survival distribution
axes[0,0].bar(['Died', 'Survived'], df['Survived'].value_counts().values)
axes[0,0].set_title('Survival Distribution')
axes[0,0].set_ylabel('Count')

# Survival by Gender
pd.crosstab(df['Sex'], df['Survived']).plot(kind='bar', ax=axes[0,1])
axes[0,1].set_title('Survival by Gender')
axes[0,1].set_ylabel('Count')
axes[0,1].legend(['Died', 'Survived'])
axes[0,1].tick_params(axis='x', rotation=0)

# Survival by Class
pd.crosstab(df['Pclass'], df['Survived']).plot(kind='bar', ax=axes[0,2])
axes[0,2].set_title('Survival by Passenger Class')
axes[0,2].set_ylabel('Count')
axes[0,2].legend(['Died', 'Survived'])
axes[0,2].tick_params(axis='x', rotation=0)

# Age distribution
axes[1,0].hist(df['Age'].dropna(), bins=30, alpha=0.7)
axes[1,0].set_title('Age Distribution')
axes[1,0].set_xlabel('Age')
axes[1,0].set_ylabel('Count')

# Fare distribution
axes[1,1].hist(df['Fare'].dropna(), bins=30, alpha=0.7)
axes[1,1].set_title('Fare Distribution')
axes[1,1].set_xlabel('Fare')
axes[1,1].set_ylabel('Count')

# Survival by Embarked
pd.crosstab(df['Embarked'], df['Survived']).plot(kind='bar', ax=axes[1,2])
axes[1,2].set_title('Survival by Port of Embarkation')
axes[1,2].set_ylabel('Count')
axes[1,2].legend(['Died', 'Survived'])
axes[1,2].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.show()

# ============================================================================
# CELL 5: Data Cleaning and Feature Engineering
# ============================================================================
# Create a copy for preprocessing
df_clean = df.copy()

print("Original missing values:")
print(df_clean.isnull().sum())

# Handle missing values
# Age: Fill with median
df_clean['Age'].fillna(df_clean['Age'].median(), inplace=True)

# Embarked: Fill with mode (most common)
df_clean['Embarked'].fillna(df_clean['Embarked'].mode()[0], inplace=True)

# Fare: Fill with median
df_clean['Fare'].fillna(df_clean['Fare'].median(), inplace=True)

# Drop Cabin (too many missing values)
df_clean.drop(['Cabin'], axis=1, inplace=True)

print("\nAfter handling missing values:")
print(df_clean.isnull().sum())

# Feature Engineering
# Create family size feature
df_clean['FamilySize'] = df_clean['SibSp'] + df_clean['Parch'] + 1

# Create age groups
df_clean['AgeGroup'] = pd.cut(df_clean['Age'], 
                             bins=[0, 12, 18, 35, 60, 100], 
                             labels=['Child', 'Teen', 'Adult', 'Middle', 'Senior'])

# Create fare groups
df_clean['FareGroup'] = pd.cut(df_clean['Fare'], 
                              bins=[0, 7.91, 14.45, 31, 1000], 
                              labels=['Low', 'Medium', 'High', 'Very High'])

print(f"\nNew features created:")
print(f"FamilySize: {df_clean['FamilySize'].describe()}")
print(f"AgeGroup distribution:\n{df_clean['AgeGroup'].value_counts()}")
print(f"FareGroup distribution:\n{df_clean['FareGroup'].value_counts()}")

# ============================================================================
# CELL 6: Encode Categorical Variables
# ============================================================================
# Select features for modeling
features_to_encode = ['Sex', 'Embarked', 'AgeGroup', 'FareGroup']
features_numeric = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'FamilySize']

# Create a dataframe for modeling
df_model = df_clean.copy()

# Encode categorical variables
label_encoders = {}
for feature in features_to_encode:
    le = LabelEncoder()
    df_model[feature + '_encoded'] = le.fit_transform(df_model[feature].astype(str))
    label_encoders[feature] = le
    print(f"Encoded {feature}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Select final features for modeling
feature_columns = features_numeric + [f + '_encoded' for f in features_to_encode]
X = df_model[feature_columns]
y = df_model['Survived']

print(f"\nFinal feature set: {feature_columns}")
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# ============================================================================
# CELL 7: Train-Test Split
# ============================================================================
# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape}")
print(f"Test set size: {X_test.shape}")
print(f"Training set survival rate: {y_train.mean():.3f}")
print(f"Test set survival rate: {y_test.mean():.3f}")

# Check feature distributions
print("\nTraining set feature summary:")
print(X_train.describe())

# ============================================================================
# CELL 8: Feature Scaling
# ============================================================================
# Initialize and fit the scaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for easier handling
X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_columns)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=feature_columns)

print("Features scaled successfully!")
print("\nScaled feature summary (training set):")
print(X_train_scaled.describe())

# Compare before and after scaling
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Before scaling
X_train.hist(ax=axes[0], bins=20, alpha=0.7)
axes[0].set_title('Features Before Scaling')
axes[0].set_xlabel('Feature Values')
axes[0].set_ylabel('Frequency')

# After scaling
X_train_scaled.hist(ax=axes[1], bins=20, alpha=0.7)
axes[1].set_title('Features After Scaling')
axes[1].set_xlabel('Standardized Values')
axes[1].set_ylabel('Frequency')

plt.tight_layout()
plt.show()

# ============================================================================
# CELL 9: Train Logistic Regression Model
# ============================================================================
# Initialize and train the model
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train_scaled, y_train)

print("Logistic Regression Model Trained!")
print(f"Model coefficients: {model.coef_[0]}")
print(f"Model intercept: {model.intercept_[0]}")

# Feature importance (absolute coefficients)
feature_importance = pd.DataFrame({
    'Feature': feature_columns,
    'Coefficient': model.coef_[0],
    'Abs_Coefficient': np.abs(model.coef_[0])
}).sort_values('Abs_Coefficient', ascending=False)

print("\nFeature Importance (sorted by absolute coefficient):")
print(feature_importance)

# Plot feature importance
plt.figure(figsize=(10, 6))
plt.barh(range(len(feature_importance)), feature_importance['Abs_Coefficient'])
plt.yticks(range(len(feature_importance)), feature_importance['Feature'])
plt.xlabel('Absolute Coefficient Value')
plt.title('Feature Importance in Logistic Regression')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# ============================================================================
# CELL 10: Make Predictions
# ============================================================================
# Make predictions
y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

# Get prediction probabilities
y_train_proba = model.predict_proba(X_train_scaled)[:, 1]
y_test_proba = model.predict_proba(X_test_scaled)[:, 1]

print("Predictions completed!")
print(f"Training predictions shape: {y_train_pred.shape}")
print(f"Test predictions shape: {y_test_pred.shape}")
print(f"Sample predictions: {y_test_pred[:10]}")
print(f"Sample probabilities: {y_test_proba[:10]}")

# ============================================================================
# CELL 11: Model Evaluation - Metrics
# ============================================================================
# Calculate metrics
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)
precision = precision_score(y_test, y_test_pred)
recall = recall_score(y_test, y_test_pred)
f1 = f1_score(y_test, y_test_pred)
auc_roc = roc_auc_score(y_test, y_test_proba)

print("MODEL PERFORMANCE METRICS")
print("=" * 40)
print(f"Training Accuracy: {train_accuracy:.4f}")
print(f"Test Accuracy:     {test_accuracy:.4f}")
print(f"Precision:         {precision:.4f}")
print(f"Recall:            {recall:.4f}")
print(f"F1-Score:          {f1:.4f}")
print(f"AUC-ROC:           {auc_roc:.4f}")

# Detailed classification report
print("\nDETAILED CLASSIFICATION REPORT:")
print(classification_report(y_test, y_test_pred, target_names=['Died', 'Survived']))

# ============================================================================
# CELL 12: Model Evaluation - Visualizations
# ============================================================================
# Create evaluation plots
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. Confusion Matrix
cm = confusion_matrix(y_test, y_test_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
axes[0].set_title('Confusion Matrix')
axes[0].set_ylabel('True Label')
axes[0].set_xlabel('Predicted Label')
axes[0].set_xticklabels(['Died', 'Survived'])
axes[0].set_yticklabels(['Died', 'Survived'])

# 2. ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_test_proba)
axes[1].plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_roc:.3f})', linewidth=2)
axes[1].plot([0, 1], [0, 1], 'k--', label='Random Classifier')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC Curve')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# 3. Prediction Distribution
axes[2].hist(y_test_proba[y_test == 0], alpha=0.7, bins=20, label='Did not survive', density=True)
axes[2].hist(y_test_proba[y_test == 1], alpha=0.7, bins=20, label='Survived', density=True)
axes[2].set_xlabel('Predicted Probability of Survival')
axes[2].set_ylabel('Density')
axes[2].set_title('Distribution of Predicted Probabilities')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ============================================================================
# CELL 13: Analyze Predictions - Examples
# ============================================================================
# Create a results dataframe
results_df = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_test_pred,
    'Probability': y_test_proba,
    'Correct': (y_test.values == y_test_pred)
})

print("PREDICTION ANALYSIS")
print("=" * 40)
print(f"Total test samples: {len(results_df)}")
print(f"Correct predictions: {results_df['Correct'].sum()}")
print(f"Incorrect predictions: {(~results_df['Correct']).sum()}")
print(f"Accuracy: {results_df['Correct'].mean():.4f}")

# Show some examples
print("\nHigh confidence correct predictions:")
high_conf_correct = results_df[
    (results_df['Correct'] == True) & 
    ((results_df['Probability'] > 0.8) | (results_df['Probability'] < 0.2))
].head(5)
print(high_conf_correct)

print("\nHigh confidence incorrect predictions:")
high_conf_incorrect = results_df[
    (results_df['Correct'] == False) & 
    ((results_df['Probability'] > 0.8) | (results_df['Probability'] < 0.2))
].head(5)
print(high_conf_incorrect)

# ============================================================================
# CELL 14: Feature Analysis
# ============================================================================
# Analyze feature contributions for sample predictions
def analyze_prediction(passenger_idx, X_scaled, y_true, y_pred, y_proba, coefficients, feature_names):
    """Analyze individual prediction"""
    sample = X_scaled.iloc[passenger_idx]
    
    print(f"Passenger {passenger_idx}:")
    print(f"  True outcome: {'Survived' if y_true.iloc[passenger_idx] else 'Died'}")
    print(f"  Predicted: {'Survived' if y_pred[passenger_idx] else 'Died'}")
    print(f"  Probability of survival: {y_proba[passenger_idx]:.3f}")
    
    # Calculate feature contributions
    contributions = sample * coefficients
    
    print("  Top positive contributions (increase survival probability):")
    top_positive = contributions.nlargest(3)
    for feature, contrib in top_positive.items():
        print(f"    {feature}: {contrib:.3f}")
    
    print("  Top negative contributions (decrease survival probability):")
    top_negative = contributions.nsmallest(3)
    for feature, contrib in top_negative.items():
        print(f"    {feature}: {contrib:.3f}")
    print()

# Analyze a few sample predictions
print("INDIVIDUAL PREDICTION ANALYSIS")
print("=" * 40)

# Get some interesting cases
sample_indices = [0, 1, 10, 20, 50]  # You can change these
for idx in sample_indices:
    if idx < len(X_test_scaled):
        analyze_prediction(idx, X_test_scaled, y_test, y_test_pred, y_test_proba, 
                         model.coef_[0], feature_columns)

# ============================================================================
# CELL 15: Make Predictions on New Data
# ============================================================================
# Function to make predictions on new passenger data
def predict_survival(pclass, sex, age, sibsp, parch, fare, embarked):
    """
    Predict survival for a new passenger
    
    Parameters:
    - pclass: Passenger class (1, 2, or 3)
    - sex: 'male' or 'female'
    - age: Age in years
    - sibsp: Number of siblings/spouses aboard
    - parch: Number of parents/children aboard
    - fare: Passenger fare
    - embarked: Port of embarkation ('C', 'Q', 'S')
    """
    
    # Create feature vector
    family_size = sibsp + parch + 1
    
    # Create age group
    if age <= 12:
        age_group = 'Child'
    elif age <= 18:
        age_group = 'Teen'
    elif age <= 35:
        age_group = 'Adult'
    elif age <= 60:
        age_group = 'Middle'
    else:
        age_group = 'Senior'
    
    # Create fare group
    if fare <= 7.91:
        fare_group = 'Low'
    elif fare <= 14.45:
        fare_group = 'Medium'
    elif fare <= 31:
        fare_group = 'High'
    else:
        fare_group = 'Very High'
    
    # Encode categorical variables
    sex_encoded = label_encoders['Sex'].transform([sex])[0]
    embarked_encoded = label_encoders['Embarked'].transform([embarked])[0]
    age_group_encoded = label_encoders['AgeGroup'].transform([age_group])[0]
    fare_group_encoded = label_encoders['FareGroup'].transform([fare_group])[0]
    
    # Create feature array
    features = np.array([[pclass, age, sibsp, parch, fare, family_size,
                         sex_encoded, embarked_encoded, age_group_encoded, fare_group_encoded]])
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Make prediction
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0][1]
    
    return prediction, probability

# Example predictions for new passengers
print("PREDICTIONS FOR NEW PASSENGERS")
print("=" * 40)

# Example 1: Young female in 1st class
pred1, prob1 = predict_survival(pclass=1, sex='female', age=22, sibsp=1, parch=0, fare=80, embarked='S')
print(f"Young female, 1st class: {'Survived' if pred1 else 'Died'} (Probability: {prob1:.3f})")

# Example 2: Adult male in 3rd class
pred2, prob2 = predict_survival(pclass=3, sex='male', age=30, sibsp=0, parch=0, fare=8, embarked='S')
print(f"Adult male, 3rd class: {'Survived' if pred2 else 'Died'} (Probability: {prob2:.3f})")

# Example 3: Child with family
pred3, prob3 = predict_survival(pclass=2, sex='male', age=8, sibsp=1, parch=1, fare=25, embarked='C')
print(f"Child with family, 2nd class: {'Survived' if pred3 else 'Died'} (Probability: {prob3:.3f})")

print("\n" + "=" * 60)
print("TITANIC SURVIVAL PREDICTION ANALYSIS COMPLETE!")
print("=" * 60)
print(f"Final Model Accuracy: {test_accuracy:.1%}")
print(f"Key Insights:")
print(f"- Most important features: {', '.join(feature_importance.head(3)['Feature'].tolist())}")
print(f"- Model performs well with AUC-ROC: {auc_roc:.3f}")
print(f"- Precision: {precision:.3f}, Recall: {recall:.3f}")