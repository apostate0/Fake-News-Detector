"""
CET313 AI Lab - Workshop 6: Machine Learning
Student Performance Dataset Analysis
"""

# Exercise 2: Install required libraries
# Note: These should be installed in your environment first:
# !pip install pandas numpy matplotlib scikit-learn

# Exercise 5: Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def main():
    print("=" * 60)
    print("CET313 AI Lab - Workshop 6: Machine Learning")
    print("Student Performance Dataset Analysis")
    print("=" * 60)
    
    # Exercise 5: Load the dataset
    print("\nExercise 5: Loading the dataset...")
    try:
        file_name = 'student-mat.csv'
        df = pd.read_csv(file_name, sep=';')
        print("Dataset loaded successfully!")
        print("\nFirst 5 rows of the dataset:")
        display(df.head())
    except FileNotFoundError:
        print("Error: student-mat.csv not found. Please download the dataset from:")
        print("https://archive.ics.uci.edu/ml/datasets/student+performance")
        return
    
    # Exercise 6: Display basic information about the dataset
    print("\n" + "="*50)
    print("Exercise 6: Basic Dataset Information")
    print("="*50)
    print(f"Shape of the DataFrame: {df.shape}")
    print(f"\nColumns in the DataFrame:")
    for i, col in enumerate(df.columns, 1):
        print(f"{i:2d}. {col}")
    
    # Exercise 7: Display summary statistics
    print("\n" + "="*50)
    print("Exercise 7: Summary Statistics")
    print("="*50)
    print("\nSummary Statistics of numerical columns:")
    display(df.describe())
    
    # Exercise 8: Check for missing values
    print("\n" + "="*50)
    print("Exercise 8: Missing Values Check")
    print("="*50)
    missing_values = df.isnull().sum()
    print("\nMissing Values:")
    for col, count in missing_values.items():
        if count > 0:
            print(f"{col}: {count}")
    if missing_values.sum() == 0:
        print("No missing values found in the dataset!")
    
    # Exercise 9: Check for duplicate rows
    print("\n" + "="*50)
    print("Exercise 9: Duplicate Rows Check")
    print("="*50)
    duplicate_count = df.duplicated().sum()
    print(f"\nNumber of duplicate rows: {duplicate_count}")
    if duplicate_count == 0:
        print("No duplicate rows found!")
    
    # Exercise 10: Check column data types
    print("\n" + "="*50)
    print("Exercise 10: Column Data Types")
    print("="*50)
    print("\nData types of the columns:")
    for col, dtype in df.dtypes.items():
        print(f"{col:20s}: {dtype}")
    
    # Exercise 11: Correlation heatmap
    print("\n" + "="*50)
    print("Exercise 11: Correlation Heatmap")
    print("="*50)
    numerical_columns = df.select_dtypes(include=['int64', 'float64'])
    correlations = numerical_columns.corr()
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(correlations, annot=True, cmap='coolwarm', center=0, 
                square=True, fmt='.2f', cbar_kws={"shrink": .8})
    plt.title('Correlation Heatmap of Student Performance Dataset', fontsize=16, pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()
    
    # Exercise 12: Value counts for categorical variables
    print("\n" + "="*50)
    print("Exercise 12: Categorical Variables Analysis")
    print("="*50)
    categorical_cols = df.select_dtypes(include=['object']).columns
    print("\nValue Counts for Categorical Variables:")
    
    for col in categorical_cols:
        print(f"\n{col.upper()}:")
        value_counts = df[col].value_counts()
        for category, count in value_counts.items():
            print(f"  {category:15s}: {count} ({count/len(df)*100:.1f}%)")
    
    # Exercise 13: Visualize age distribution
    print("\n" + "="*50)
    print("Exercise 13: Age Distribution Visualization")
    print("="*50)
    
    plt.figure(figsize=(12, 4))
    
    # Histogram
    plt.subplot(1, 2, 1)
    plt.hist(df['age'], bins=15, color='skyblue', edgecolor='black', alpha=0.7)
    plt.title('Histogram of Age', fontsize=14)
    plt.xlabel('Age')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    # Box plot
    plt.subplot(1, 2, 2)
    plt.boxplot(df['age'], patch_artist=True, boxprops=dict(facecolor='lightblue'))
    plt.title('Box Plot of Age', fontsize=14)
    plt.ylabel('Age')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Exercise 14-16: Single Variable Linear Regression
    print("\n" + "="*50)
    print("Exercise 14-16: Single Variable Linear Regression")
    print("="*50)
    
    # Selecting the feature and target variables
    X = df[['G1']]  # Feature variable
    y = df['G3']     # Target variable
    
    # Splitting the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Creating and fitting the model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Predicting the target values
    y_pred = model.predict(X_test)
    
    print(f"Linear Regression Model: G3 = {model.coef_[0]:.3f} * G1 + {model.intercept_:.3f}")
    print(f"Training set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    # Exercise 15: Model performance metrics
    print("\n" + "="*50)
    print("Exercise 15: Model Performance Metrics")
    print("="*50)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Mean Absolute Error (MAE): {mae:.3f}")
    print(f"Mean Squared Error (MSE): {mse:.3f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.3f}")
    print(f"R-squared (R²): {r2:.3f}")
    print(f"Model explains {r2*100:.1f}% of the variance in G3")
    
    # Exercise 16: Visualize regression results
    print("\n" + "="*50)
    print("Exercise 16: Regression Visualization")
    print("="*50)
    
    plt.figure(figsize=(10, 6))
    plt.scatter(X_test, y_test, color='black', alpha=0.6, label='Actual data', s=30)
    plt.plot(X_test, y_pred, color='blue', linewidth=3, label='Regression line')
    plt.title('Single Variable Linear Regression: G1 vs G3', fontsize=14)
    plt.xlabel('First Test Grade (G1)')
    plt.ylabel('Final Grade (G3)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # Exercise 17: Test 3 different independent variables
    print("\n" + "="*50)
    print("Exercise 17: Comparing Different Independent Variables")
    print("="*50)
    
    # Select numeric columns (excluding target G3)
    numeric_features = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    numeric_features.remove('G3')
    
    # Test top correlated features
    correlations_with_target = correlations['G3'].abs().sort_values(ascending=False)
    top_features = correlations_with_target.drop('G3').head(3).index.tolist()
    
    print("Testing top 3 correlated features with G3:")
    results = []
    
    for feature in top_features:
        X_feat = df[[feature]]
        y_target = df['G3']
        
        X_train_feat, X_test_feat, y_train_feat, y_test_feat = train_test_split(
            X_feat, y_target, test_size=0.2, random_state=42)
        
        model_feat = LinearRegression()
        model_feat.fit(X_train_feat, y_train_feat)
        y_pred_feat = model_feat.predict(X_test_feat)
        
        r2_feat = r2_score(y_test_feat, y_pred_feat)
        mae_feat = mean_absolute_error(y_test_feat, y_pred_feat)
        
        results.append({
            'feature': feature,
            'r2': r2_feat,
            'mae': mae_feat,
            'correlation': correlations_with_target[feature]
        })
        
        print(f"\n{feature}:")
        print(f"  Correlation with G3: {correlations_with_target[feature]:.3f}")
        print(f"  R-squared: {r2_feat:.3f}")
        print(f"  MAE: {mae_feat:.3f}")
    
    # Find the best feature
    best_feature = max(results, key=lambda x: x['r2'])
    print(f"\nBest predictor: {best_feature['feature']} (R² = {best_feature['r2']:.3f})")
    
    # Exercise 18: Multivariable Linear Regression
    print("\n" + "="*50)
    print("Exercise 18: Multivariable Linear Regression")
    print("="*50)
    
    # Select multiple features based on correlation analysis
    features_multi = ['G1', 'G2', 'studytime', 'failures', 'absences']
    X_multi = df[features_multi]
    y_multi = df['G3']
    
    # Split the data
    X_train_multi, X_test_multi, y_train_multi, y_test_multi = train_test_split(
        X_multi, y_multi, test_size=0.2, random_state=42)
    
    # Create and fit the multivariable model
    model_multi = LinearRegression()
    model_multi.fit(X_train_multi, y_train_multi)
    
    # Make predictions
    y_pred_multi = model_multi.predict(X_test_multi)
    
    # Calculate metrics
    mae_multi = mean_absolute_error(y_test_multi, y_pred_multi)
    mse_multi = mean_squared_error(y_test_multi, y_pred_multi)
    rmse_multi = np.sqrt(mse_multi)
    r2_multi = r2_score(y_test_multi, y_pred_multi)
    
    print("Multivariable Linear Regression Results:")
    print(f"Features used: {', '.join(features_multi)}")
    print(f"\nModel Equation:")
    print(f"G3 = {model_multi.intercept_:.3f}")
    for i, feature in enumerate(features_multi):
        print(f"     + {model_multi.coef_[i]:.3f} * {feature}")
    
    print(f"\nPerformance Metrics:")
    print(f"Mean Absolute Error (MAE): {mae_multi:.3f}")
    print(f"Mean Squared Error (MSE): {mse_multi:.3f}")
    print(f"Root Mean Squared Error (RMSE): {rmse_multi:.3f}")
    print(f"R-squared (R²): {r2_multi:.3f}")
    print(f"Model explains {r2_multi*100:.1f}% of the variance in G3")
    
    # Compare single vs multivariable
    print(f"\nComparison:")
    print(f"Single variable (G1): R² = {r2:.3f}, MAE = {mae:.3f}")
    print(f"Multivariable:        R² = {r2_multi:.3f}, MAE = {mae_multi:.3f}")
    
    improvement = ((r2_multi - r2) / r2) * 100 if r2 != 0 else 0
    print(f"R² improvement: {improvement:.1f}%")
    
    # Feature importance visualization
    plt.figure(figsize=(10, 6))
    feature_importance = pd.DataFrame({
        'Feature': features_multi,
        'Coefficient': model_multi.coef_,
        'Abs_Coefficient': np.abs(model_multi.coef_)
    }).sort_values('Abs_Coefficient', ascending=True)
    
    plt.barh(feature_importance['Feature'], feature_importance['Coefficient'])
    plt.title('Feature Coefficients in Multivariable Linear Regression', fontsize=14)
    plt.xlabel('Coefficient Value')
    plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*60)
    print("Workshop 6 Exercises Completed Successfully!")
    print("="*60)

def display(df):
    """Alternative to Jupyter's display function for regular Python"""
    print(df.to_string())

if __name__ == "__main__":
    main()
