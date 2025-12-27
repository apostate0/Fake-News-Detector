"""
Exercise 19: Additional Dataset Analysis
Wine Quality Dataset Analysis
Demonstrates the same machine learning workflow on a different dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

def main():
    print("=" * 60)
    print("Exercise 19: Additional Dataset Analysis")
    print("Wine Quality Dataset - Machine Learning Workflow")
    print("=" * 60)
    
    # Download and load the wine quality dataset
    print("Loading Wine Quality Dataset...")
    try:
        # URL for red wine quality dataset
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
        df = pd.read_csv(url, sep=';')
        print("Dataset loaded successfully!")
        print(f"Dataset shape: {df.shape}")
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Using a sample dataset instead...")
        # Create a sample dataset if download fails
        np.random.seed(42)
        n_samples = 200
        df = pd.DataFrame({
            'alcohol': np.random.uniform(8, 15, n_samples),
            'pH': np.random.uniform(2.8, 4.0, n_samples),
            'sulphates': np.random.uniform(0.3, 2.0, n_samples),
            'citric_acid': np.random.uniform(0, 1, n_samples),
            'quality': np.random.randint(3, 9, n_samples)
        })
        print(f"Sample dataset created with shape: {df.shape}")
    
    # Display first few rows
    print("\nFirst 5 rows of the dataset:")
    print(df.head())
    
    # Basic information
    print("\n" + "="*50)
    print("Basic Dataset Information")
    print("="*50)
    print(f"Shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    
    # Summary statistics
    print("\n" + "="*50)
    print("Summary Statistics")
    print("="*50)
    print(df.describe())
    
    # Check for missing values
    print("\n" + "="*50)
    print("Missing Values Check")
    print("="*50)
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("No missing values found!")
    else:
        print(missing[missing > 0])
    
    # Check for duplicates
    print("\n" + "="*50)
    print("Duplicate Rows Check")
    print("="*50)
    duplicates = df.duplicated().sum()
    print(f"Number of duplicate rows: {duplicates}")
    
    # Data types
    print("\n" + "="*50)
    print("Data Types")
    print("="*50)
    print(df.dtypes)
    
    # Correlation heatmap
    print("\n" + "="*50)
    print("Correlation Analysis")
    print("="*50)
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    correlations = df[numerical_cols].corr()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlations, annot=True, cmap='coolwarm', center=0, 
                square=True, fmt='.2f')
    plt.title('Correlation Heatmap - Wine Quality Dataset', fontsize=14)
    plt.tight_layout()
    plt.show()
    
    # Target variable distribution
    print("\n" + "="*50)
    print("Target Variable Distribution")
    print("="*50)
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.hist(df['quality'], bins=10, color='darkred', edgecolor='black', alpha=0.7)
    plt.title('Distribution of Wine Quality')
    plt.xlabel('Quality Score')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.boxplot(df['quality'], patch_artist=True, 
                boxprops=dict(facecolor='lightcoral'))
    plt.title('Box Plot of Wine Quality')
    plt.ylabel('Quality Score')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Single Variable Linear Regression
    print("\n" + "="*50)
    print("Single Variable Linear Regression")
    print("="*50)
    
    # Find the best correlated feature with quality
    target_corr = correlations['quality'].abs().sort_values(ascending=False)
    best_feature = target_corr.drop('quality').index[0]
    
    print(f"Using '{best_feature}' as predictor for wine quality")
    print(f"Correlation with quality: {target_corr[best_feature]:.3f}")
    
    X_single = df[[best_feature]]
    y = df['quality']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_single, y, test_size=0.2, random_state=42)
    
    model_single = LinearRegression()
    model_single.fit(X_train, y_train)
    y_pred_single = model_single.predict(X_test)
    
    # Performance metrics
    mae_single = mean_absolute_error(y_test, y_pred_single)
    mse_single = mean_squared_error(y_test, y_pred_single)
    r2_single = r2_score(y_test, y_pred_single)
    
    print(f"\nSingle Variable Model Results:")
    print(f"Feature: {best_feature}")
    print(f"R-squared: {r2_single:.3f}")
    print(f"MAE: {mae_single:.3f}")
    print(f"MSE: {mse_single:.3f}")
    
    # Visualization
    plt.figure(figsize=(10, 6))
    plt.scatter(X_test, y_test, color='darkred', alpha=0.6, label='Actual data', s=30)
    plt.plot(X_test, y_pred_single, color='blue', linewidth=3, label='Regression line')
    plt.title(f'Single Variable Linear Regression: {best_feature} vs Quality')
    plt.xlabel(best_feature)
    plt.ylabel('Wine Quality')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Multivariable Linear Regression
    print("\n" + "="*50)
    print("Multivariable Linear Regression")
    print("="*50)
    
    # Select top correlated features
    top_features = target_corr.drop('quality').head(4).index.tolist()
    X_multi = df[top_features]
    
    print(f"Using features: {', '.join(top_features)}")
    
    X_train_multi, X_test_multi, y_train_multi, y_test_multi = train_test_split(
        X_multi, y, test_size=0.2, random_state=42)
    
    model_multi = LinearRegression()
    model_multi.fit(X_train_multi, y_train_multi)
    y_pred_multi = model_multi.predict(X_test_multi)
    
    # Performance metrics
    mae_multi = mean_absolute_error(y_test_multi, y_pred_multi)
    mse_multi = mean_squared_error(y_test_multi, y_pred_multi)
    r2_multi = r2_score(y_test_multi, y_pred_multi)
    
    print(f"\nMultivariable Model Results:")
    print(f"R-squared: {r2_multi:.3f}")
    print(f"MAE: {mae_multi:.3f}")
    print(f"MSE: {mse_multi:.3f}")
    
    # Model equation
    print(f"\nModel Equation:")
    print(f"Quality = {model_multi.intercept_:.3f}")
    for i, feature in enumerate(top_features):
        print(f"          + {model_multi.coef_[i]:.3f} * {feature}")
    
    # Feature importance
    plt.figure(figsize=(10, 6))
    feature_importance = pd.DataFrame({
        'Feature': top_features,
        'Coefficient': model_multi.coef_,
        'Abs_Coefficient': np.abs(model_multi.coef_)
    }).sort_values('Abs_Coefficient', ascending=True)
    
    plt.barh(feature_importance['Feature'], feature_importance['Coefficient'])
    plt.title('Feature Coefficients in Wine Quality Prediction')
    plt.xlabel('Coefficient Value')
    plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Comparison
    print("\n" + "="*50)
    print("Model Comparison")
    print("="*50)
    print(f"Single Variable ({best_feature}): R² = {r2_single:.3f}, MAE = {mae_single:.3f}")
    print(f"Multivariable:                R² = {r2_multi:.3f}, MAE = {mae_multi:.3f}")
    
    if r2_single > 0:
        improvement = ((r2_multi - r2_single) / r2_single) * 100
        print(f"R² improvement: {improvement:.1f}%")
    
    print("\n" + "="*60)
    print("Exercise 19 Completed Successfully!")
    print("Demonstrated ML workflow on Wine Quality Dataset")
    print("="*60)

if __name__ == "__main__":
    main()
