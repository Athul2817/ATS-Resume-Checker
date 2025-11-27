"""
File: 4_model_evaluation.py
Purpose: Evaluate the trained model
"""
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Import classes from training script
from model_training import ResumeJDMatcher, ResumeJDDataset

def evaluate_model():
    """Evaluate the trained model"""
    print("Loading test data...")
    
    try:
        test_df = pd.read_csv('./data/test_data.csv')
        print(f"Test samples: {len(test_df)}")
    except FileNotFoundError:
        print("Test data not found! Please run 2_data_preprocessing.py first")
        return
    
    # Load model
    print("Loading trained model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        checkpoint = torch.load('./models/resume_matcher_model.pth', map_location=device)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint['tokenizer_name'])
        model = ResumeJDMatcher(checkpoint['tokenizer_name'])
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        print("Model loaded successfully!")
    except FileNotFoundError:
        print("Model not found! Please run 3_model_training.py first")
        return
    
    # Create test dataset
    test_dataset = ResumeJDDataset(test_df, tokenizer, max_length=256)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
    
    # Make predictions
    print("Making predictions...")
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            resume_ids = batch['resume_input_ids'].to(device)
            resume_mask = batch['resume_attention_mask'].to(device)
            jd_ids = batch['jd_input_ids'].to(device)
            jd_mask = batch['jd_attention_mask'].to(device)
            scores = batch['score'].to(device)
            
            outputs = model(resume_ids, resume_mask, jd_ids, jd_mask)
            
            predictions.extend(outputs.cpu().numpy())
            actuals.extend(scores.cpu().numpy())
    
    # Convert back to 0-100 scale
    predictions = np.array(predictions) * 100
    actuals = np.array(actuals) * 100
    
    # Calculate metrics
    mae = mean_absolute_error(actuals, predictions)
    mse = mean_squared_error(actuals, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(actuals, predictions)
    
    # Calculate accuracy within different thresholds
    accuracy_5 = np.mean(np.abs(predictions - actuals) <= 5) * 100
    accuracy_10 = np.mean(np.abs(predictions - actuals) <= 10) * 100
    accuracy_15 = np.mean(np.abs(predictions - actuals) <= 15) * 100
    
    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"Root Mean Square Error (RMSE): {rmse:.2f}")
    print(f"R² Score: {r2:.4f}")
    print()
    print("Accuracy within thresholds:")
    print(f"  Within ±5 points:  {accuracy_5:.1f}%")
    print(f"  Within ±10 points: {accuracy_10:.1f}%")
    print(f"  Within ±15 points: {accuracy_15:.1f}%")
    print()
    
    # Determine if model meets accuracy requirement
    if accuracy_10 >= 90:
        print("🎉 SUCCESS: Model achieves >90% accuracy (within ±10 points)!")
    elif accuracy_15 >= 90:
        print("✅ GOOD: Model achieves >90% accuracy (within ±15 points)")
    else:
        print("⚠️  NEEDS IMPROVEMENT: Model accuracy is below 90%")
        print("Consider: More training data, longer training, or hyperparameter tuning")
    
    print("="*50)
    
    # Create comprehensive evaluation plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Actual vs Predicted scatter plot
    axes[0, 0].scatter(actuals, predictions, alpha=0.6, color='blue')
    axes[0, 0].plot([0, 100], [0, 100], 'r--', lw=2)
    axes[0, 0].set_xlabel('Actual Match Score')
    axes[0, 0].set_ylabel('Predicted Match Score')
    axes[0, 0].set_title(f'Actual vs Predicted (R² = {r2:.3f})')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Error distribution
    errors = predictions - actuals
    axes[0, 1].hist(errors, bins=20, edgecolor='black', alpha=0.7)
    axes[0, 1].axvline(x=0, color='red', linestyle='--', alpha=0.7)
    axes[0, 1].set_xlabel('Prediction Error (Predicted - Actual)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title(f'Error Distribution (MAE = {mae:.2f})')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Residual plot
    axes[1, 0].scatter(actuals, errors, alpha=0.6, color='green')
    axes[1, 0].axhline(y=0, color='red', linestyle='--', alpha=0.7)
    axes[1, 0].set_xlabel('Actual Match Score')
    axes[1, 0].set_ylabel('Residual (Predicted - Actual)')
    axes[1, 0].set_title('Residual Plot')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Accuracy by score range
    score_ranges = [(0, 25), (25, 50), (50, 75), (75, 100)]
    range_accuracies = []
    range_labels = []
    
    for low, high in score_ranges:
        mask = (actuals >= low) & (actuals < high)
        if np.sum(mask) > 0:
            range_acc = np.mean(np.abs(predictions[mask] - actuals[mask]) <= 10) * 100
            range_accuracies.append(range_acc)
            range_labels.append(f'{low}-{high}')
    
    axes[1, 1].bar(range_labels, range_accuracies, alpha=0.7, color='orange')
    axes[1, 1].set_xlabel('Score Range')
    axes[1, 1].set_ylabel('Accuracy (% within ±10)')
    axes[1, 1].set_title('Accuracy by Score Range')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./results')
    plt.tight_layout()
    plt.savefig('./results/model_evaluation.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Save detailed results
    results_df = pd.DataFrame({
        'actual_score': actuals,
        'predicted_score': predictions,
        'error': errors,
        'abs_error': np.abs(errors)
    })
    results_df.to_csv('./results/evaluation_results.csv', index=False)
    
    # Category-wise analysis if available
    if 'category' in test_df.columns:
        print("\nCategory-wise Performance:")
        print("-" * 30)
        
        test_df['predicted_score'] = predictions
        test_df['error'] = errors
        
        category_stats = test_df.groupby('category').agg({
            'match_score': ['count', 'mean'],
            'predicted_score': 'mean',
            'error': ['mean', 'std']
        }).round(2)
        
        print(category_stats)
    
    print("\nEvaluation completed!")
    print("Results saved to: ./results/")
    print("Next: Run 5_prediction_demo.py")

if __name__ == "__main__":
    evaluate_model()