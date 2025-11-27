"""
File: 3_model_training.py
Purpose: Train the resume-JD matching model
"""
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from torch.optim import AdamW
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class ResumeJDDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_length=512):
        self.data = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        resume_text = str(row['resume_text'])[:1000]  # Truncate long texts
        jd_text = str(row['jd_text'])[:1000]
        score = float(row['match_score']) / 100.0  # Normalize to 0-1
        
        # Tokenize resume
        resume_encoding = self.tokenizer(
            resume_text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Tokenize job description
        jd_encoding = self.tokenizer(
            jd_text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'resume_input_ids': resume_encoding['input_ids'].flatten(),
            'resume_attention_mask': resume_encoding['attention_mask'].flatten(),
            'jd_input_ids': jd_encoding['input_ids'].flatten(),
            'jd_attention_mask': jd_encoding['attention_mask'].flatten(),
            'score': torch.tensor(score, dtype=torch.float32)
        }

class ResumeJDMatcher(nn.Module):
    def __init__(self, model_name='distilbert-base-uncased'):
        super(ResumeJDMatcher, self).__init__()
        
        self.bert = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size
        
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, resume_ids, resume_mask, jd_ids, jd_mask):
        # Get BERT embeddings
        resume_output = self.bert(input_ids=resume_ids, attention_mask=resume_mask)
        jd_output = self.bert(input_ids=jd_ids, attention_mask=jd_mask)
        
        # Use [CLS] token embeddings
        resume_emb = resume_output.last_hidden_state[:, 0, :]
        jd_emb = jd_output.last_hidden_state[:, 0, :]
        
        # Combine embeddings
        combined = torch.cat([
            resume_emb,
            jd_emb,
            torch.abs(resume_emb - jd_emb)  # Element-wise difference
        ], dim=1)
        
        combined = self.dropout(combined)
        similarity_score = self.classifier(combined)
        
        return similarity_score.squeeze()

def train_model():
    """Main training function"""
    print("Loading data...")
    
    try:
        train_df = pd.read_csv('./data/train_data.csv')
        val_df = pd.read_csv('./data/val_data.csv')
        print(f"Training samples: {len(train_df)}")
        print(f"Validation samples: {len(val_df)}")
    except FileNotFoundError:
        print("Training data not found! Please run 2_data_preprocessing.py first")
        return
    
    # Initialize tokenizer and model
    print("Initializing model...")
    tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
    model = ResumeJDMatcher('distilbert-base-uncased')
    
    # Create datasets
    train_dataset = ResumeJDDataset(train_df, tokenizer, max_length=256)
    val_dataset = ResumeJDDataset(val_df, tokenizer, max_length=256)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    
    # Setup training
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5)
    criterion = nn.MSELoss()
    
    # Training loop
    num_epochs = 3
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        total_train_loss = 0
        
        print(f"Epoch {epoch+1}/{num_epochs}")
        train_pbar = tqdm(train_loader, desc="Training")
        
        for batch in train_pbar:
            optimizer.zero_grad()
            
            # Move to device
            resume_ids = batch['resume_input_ids'].to(device)
            resume_mask = batch['resume_attention_mask'].to(device)
            jd_ids = batch['jd_input_ids'].to(device)
            jd_mask = batch['jd_attention_mask'].to(device)
            scores = batch['score'].to(device)
            
            # Forward pass
            outputs = model(resume_ids, resume_mask, jd_ids, jd_mask)
            loss = criterion(outputs, scores)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()
            train_pbar.set_postfix({'loss': loss.item()})
        
        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)
        
        # Validation
        model.eval()
        total_val_loss = 0
        val_predictions = []
        val_actuals = []
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc="Validation")
            for batch in val_pbar:
                resume_ids = batch['resume_input_ids'].to(device)
                resume_mask = batch['resume_attention_mask'].to(device)
                jd_ids = batch['jd_input_ids'].to(device)
                jd_mask = batch['jd_attention_mask'].to(device)
                scores = batch['score'].to(device)
                
                outputs = model(resume_ids, resume_mask, jd_ids, jd_mask)
                loss = criterion(outputs, scores)
                
                total_val_loss += loss.item()
                
                val_predictions.extend(outputs.cpu().numpy())
                val_actuals.extend(scores.cpu().numpy())
        
        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        
        # Calculate metrics
        val_predictions = np.array(val_predictions) * 100  # Convert back to 0-100 scale
        val_actuals = np.array(val_actuals) * 100
        
        mae = mean_absolute_error(val_actuals, val_predictions)
        r2 = r2_score(val_actuals, val_predictions)
        
        print(f"Epoch {epoch+1}:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}")
        print(f"  Val MAE: {mae:.2f}")
        print(f"  Val R²: {r2:.4f}")
        print()
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'tokenizer_name': 'distilbert-base-uncased'
    }, './models/resume_matcher_model.pth')
    
    # Plot training history
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training History')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.scatter(val_actuals, val_predictions, alpha=0.6)
    plt.plot([0, 100], [0, 100], 'r--', lw=2)
    plt.xlabel('Actual Score')
    plt.ylabel('Predicted Score')
    plt.title(f'Validation Results (R² = {r2:.3f})')
    
    plt.tight_layout()
    plt.savefig('./results/training_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Model training completed!")
    print("Model saved to: ./models/resume_matcher_model.pth")
    print("Next: Run 4_model_evaluation.py")

if __name__ == "__main__":
    train_model()