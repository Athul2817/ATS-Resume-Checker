"""
File: 5_prediction_demo.py
Purpose: Demo script to test the model with new resume-JD pairs
"""
import pandas as pd
import torch
from transformers import AutoTokenizer
import numpy as np

# Import model class
from model_training import ResumeJDMatcher

class ResumeJDPredictor:
    def __init__(self, model_path='./models/resume_matcher_model.pth'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model
        checkpoint = torch.load(model_path, map_location=self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint['tokenizer_name'])
        self.model = ResumeJDMatcher(checkpoint['tokenizer_name'])
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Model loaded successfully on {self.device}")
    
    def predict_match(self, resume_text, jd_text):
        """Predict match score for a resume and job description pair"""
        # Preprocess texts
        resume_text = str(resume_text)[:1000]
        jd_text = str(jd_text)[:1000]
        
        # Tokenize
        resume_encoding = self.tokenizer(
            resume_text,
            truncation=True,
            padding='max_length',
            max_length=256,
            return_tensors='pt'
        )
        
        jd_encoding = self.tokenizer(
            jd_text,
            truncation=True,
            padding='max_length',
            max_length=256,
            return_tensors='pt'
        )
        
        # Move to device
        resume_ids = resume_encoding['input_ids'].to(self.device)
        resume_mask = resume_encoding['attention_mask'].to(self.device)
        jd_ids = jd_encoding['input_ids'].to(self.device)
        jd_mask = jd_encoding['attention_mask'].to(self.device)
        
        # Predict
        with torch.no_grad():
            output = self.model(resume_ids, resume_mask, jd_ids, jd_mask)
            score = output.item() * 100  # Convert to 0-100 scale
        
        return round(score, 2)
    
    def batch_predict(self, resume_list, jd_list):
        """Predict match scores for multiple resume-JD pairs"""
        scores = []
        for resume, jd in zip(resume_list, jd_list):
            score = self.predict_match(resume, jd)
            scores.append(score)
        return scores

def demo_predictions():
    """Demo function with sample predictions"""
    print("Loading model for predictions...")
    
    try:
        predictor = ResumeJDPredictor()
    except FileNotFoundError:
        print("Model not found! Please run 3_model_training.py first")
        return
    
    # Sample resume texts
    sample_resumes = {
        "Data Scientist": """
        John Doe - Data Scientist with 3 years of experience in machine learning and statistical analysis.
        Skills: Python, R, SQL, pandas, numpy, scikit-learn, TensorFlow, matplotlib, seaborn.
        Experience with A/B testing, predictive modeling, and data visualization.
        Master's degree in Statistics. Worked on customer segmentation and recommendation systems.
        """,
        
        "Web Developer": """
        Jane Smith - Full Stack Web Developer with 4 years of experience.
        Skills: JavaScript, React, Node.js, Express, HTML, CSS, MongoDB, MySQL, Git.
        Experience building responsive web applications and RESTful APIs.
        Bachelor's degree in Computer Science. Expertise in modern web development frameworks.
        """,
        
        "HR Manager": """
        Mike Johnson - HR Manager with 5 years of experience in human resources.
        Skills: Recruitment, employee relations, performance management, HRIS systems.
        Experience with labor law compliance, training and development, compensation planning.
        MBA in Human Resources. Led hiring initiatives for 200+ employees.
        """
    }
    
    # Sample job descriptions
    sample_jds = {
        "Data Science": """
        We are seeking a Data Scientist to join our analytics team. The ideal candidate should have
        experience with Python, machine learning, and statistical analysis. Required skills include
        pandas, numpy, scikit-learn, and data visualization tools. Experience with deep learning
        frameworks like TensorFlow is preferred. Master's degree in a quantitative field required.
        """,
        
        "Web Development": """
        Looking for a Full Stack Developer with expertise in JavaScript and modern web frameworks.
        Required skills: React, Node.js, HTML, CSS, database management (SQL/NoSQL).
        Experience with RESTful API development and version control (Git) is essential.
        Bachelor's degree in Computer Science or related field preferred.
        """,
        
        "Marketing": """
        We need a Marketing Manager to lead our digital marketing efforts. Required skills include
        social media marketing, content creation, SEO, Google Analytics, and campaign management.
        Experience with email marketing platforms and graphic design tools is preferred.
        Bachelor's degree in Marketing or related field required.
        """
    }
    
    print("\n" + "="*60)
    print("RESUME-JOB DESCRIPTION MATCHING DEMO")
    print("="*60)
    
    # Test all combinations
    results = []
    
    for resume_type, resume_text in sample_resumes.items():
        print(f"\nResume: {resume_type}")
        print("-" * 40)
        
        for jd_type, jd_text in sample_jds.items():
            score = predictor.predict_match(resume_text, jd_text)
            
            # Determine match quality
            if score >= 80:
                match_quality = "Excellent Match 🟢"
            elif score >= 60:
                match_quality = "Good Match 🟡"
            elif score >= 40:
                match_quality = "Fair Match 🟠"
            else:
                match_quality = "Poor Match 🔴"
            
            print(f"  vs {jd_type:15} | Score: {score:5.1f}% | {match_quality}")
            
            results.append({
                'resume_type': resume_type,
                'jd_type': jd_type,
                'match_score': score,
                'is_correct_match': resume_type.replace(' ', '').lower() in jd_type.lower()
            })
    
    # Analysis
    results_df = pd.DataFrame(results)
    
    print("\n" + "="*60)
    print("ANALYSIS")
    print("="*60)
    
    correct_matches = results_df[results_df['is_correct_match'] == True]
    incorrect_matches = results_df[results_df['is_correct_match'] == False]
    
    print(f"Average score for correct matches: {correct_matches['match_score'].mean():.1f}%")
    print(f"Average score for incorrect matches: {incorrect_matches['match_score'].mean():.1f}%")
    
    # Check if model can distinguish correct vs incorrect matches
    if correct_matches['match_score'].mean() > incorrect_matches['match_score'].mean() + 10:
        print("✅ Model successfully distinguishes good matches from poor matches!")
    else:
        print("⚠️  Model may need more training to better distinguish matches")
    
    # Save results
    results_df.to_csv('./results/demo_results.csv', index=False)
    
    print(f"\nDemo completed! Results saved to: ./results/demo_results.csv")
    
    # Interactive prediction
    print("\n" + "="*60)
    print("INTERACTIVE PREDICTION")
    print("="*60)
    print("Enter your own resume and job description for matching:")
    
    try:
        print("\nPaste your resume text (press Enter twice when done):")
        resume_lines = []
        while True:
            line = input()
            if line == "":
                break
            resume_lines.append(line)
        
        user_resume = " ".join(resume_lines)
        
        if user_resume.strip():
            print("\nPaste job description (press Enter twice when done):")
            jd_lines = []
            while True:
                line = input()
                if line == "":
                    break
                jd_lines.append(line)
            
            user_jd = " ".join(jd_lines)
            
            if user_jd.strip():
                score = predictor.predict_match(user_resume, user_jd)
                
                print(f"\n🎯 MATCH SCORE: {score:.1f}%")
                
                if score >= 80:
                    print("🟢 Excellent match! This candidate is highly suitable for the role.")
                elif score >= 60:
                    print("🟡 Good match! This candidate meets most requirements.")
                elif score >= 40:
                    print("🟠 Fair match! Some relevant skills but may need development.")
                else:
                    print("🔴 Poor match! Significant gaps in required skills.")
            else:
                print("No job description entered.")
        else:
            print("No resume entered.")
            
    except KeyboardInterrupt:
        print("\nDemo ended by user.")

if __name__ == "__main__":
    demo_predictions()