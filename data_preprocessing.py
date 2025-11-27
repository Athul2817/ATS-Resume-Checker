"""
File: 2_data_preprocessing.py
Purpose: Clean and prepare data for training
"""
import pandas as pd
import numpy as np
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

def clean_text(text):
    """Clean and preprocess text data"""
    if pd.isna(text):
        return ""
    
    text = str(text).lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s\-\+\#\.]', ' ', text)
    text = text.strip()
    
    return text

def extract_skills(text):
    """Extract skills from text"""
    # Common tech skills - expand this list based on your dataset
    skills_list = [
        'python', 'java', 'javascript', 'html', 'css', 'sql', 'react', 'angular',
        'node', 'express', 'django', 'flask', 'mongodb', 'mysql', 'postgresql',
        'aws', 'azure', 'docker', 'kubernetes', 'git', 'machine learning',
        'data science', 'artificial intelligence', 'deep learning', 'tensorflow',
        'pytorch', 'pandas', 'numpy', 'scikit-learn', 'tableau', 'power bi'
    ]
    
    text = text.lower()
    found_skills = []
    for skill in skills_list:
        if skill in text:
            found_skills.append(skill)
    
    return found_skills

def create_job_descriptions():
    """Create job descriptions for each resume category"""
    job_descriptions = {
        'Data Science': """
        We are looking for a Data Scientist with experience in Python, machine learning,
        and statistical analysis. Required skills include pandas, numpy, scikit-learn,
        SQL, and data visualization tools like matplotlib and seaborn. Experience with
        deep learning frameworks like TensorFlow or PyTorch is preferred.
        """,
        
        'Web Designing': """
        Seeking a Web Designer with expertise in HTML, CSS, JavaScript, and responsive
        design. Experience with React, Angular, or Vue.js is highly valued. Knowledge
        of UI/UX principles, Adobe Creative Suite, and modern web development practices
        is required.
        """,
        
        'Human Resources': """
        Looking for an HR professional with experience in recruitment, employee relations,
        and HR policies. Strong communication skills, knowledge of labor laws, and
        experience with HRIS systems are required. Certification in HR management
        is preferred.
        """,
        
        'Advocate': """
        Seeking a qualified Advocate with strong legal research and writing skills.
        Experience in litigation, contract law, and client representation is required.
        Knowledge of legal databases and court procedures is essential.
        """,
        
        'Business Analyst': """
        We need a Business Analyst with experience in requirements gathering, process
        improvement, and data analysis. Skills in SQL, Excel, and business intelligence
        tools are required. Knowledge of project management methodologies is preferred.
        """,
        
        'Software Engineering': """
        Looking for a Software Engineer with experience in programming languages like
        Java, Python, or C++. Knowledge of software development lifecycle, database
        design, and web technologies is required. Experience with agile methodologies
        is preferred.
        """
    }
    return job_descriptions

def calculate_match_score(resume_text, jd_text):
    """Calculate match score between resume and job description"""
    resume_skills = set(extract_skills(resume_text))
    jd_skills = set(extract_skills(jd_text))
    
    if len(jd_skills) == 0:
        return np.random.uniform(50, 80)  # Random score if no skills found
    
    # Calculate skill overlap
    common_skills = resume_skills.intersection(jd_skills)
    skill_score = len(common_skills) / len(jd_skills) * 100
    
    # Add some randomness to make it more realistic
    noise = np.random.uniform(-10, 10)
    final_score = max(0, min(100, skill_score * 0.7 + 30 + noise))
    
    return round(final_score, 2)

def preprocess_data():
    """Main preprocessing function"""
    print("Loading data...")
    
    # Load resume data
    try:
        df_resume = pd.read_csv('./data/Resume.csv')
        print(f"Loaded {len(df_resume)} resumes")
        print(f"Resume columns: {list(df_resume.columns)}")
    except FileNotFoundError:
        print("Resume.csv not found! Please run 1_setup_and_download.py first")
        return
    
    # Check column names and adjust
    text_column = None
    category_column = None
    
    for col in df_resume.columns:
        if 'resume' in col.lower() or 'text' in col.lower():
            text_column = col
        elif 'category' in col.lower() or 'label' in col.lower():
            category_column = col
    
    if text_column is None:
        text_column = df_resume.columns[0]  # Assume first column is text
    if category_column is None:
        category_column = df_resume.columns[-1]  # Assume last column is category
    
    print(f"Using text column: {text_column}")
    print(f"Using category column: {category_column}")
    
    # Clean data
    print("Cleaning text data...")
    df_resume['cleaned_resume'] = df_resume[text_column].apply(clean_text)
    
    # Get job descriptions
    job_descriptions = create_job_descriptions()
    
    # Create training data
    print("Creating training pairs...")
    training_data = []
    
    for idx, row in df_resume.iterrows():
        resume_text = row['cleaned_resume']
        category = row[category_column]
        
        # Positive example - match with correct JD
        if category in job_descriptions:
            jd_text = job_descriptions[category]
            score = calculate_match_score(resume_text, jd_text)
            # Boost score for correct matches
            score = min(100, score + np.random.uniform(20, 30))
            
            training_data.append({
                'resume_text': resume_text,
                'jd_text': clean_text(jd_text),
                'match_score': score,
                'category': category
            })
        
        # Negative examples - match with wrong JDs
        other_categories = [cat for cat in job_descriptions.keys() if cat != category]
        for wrong_category in np.random.choice(other_categories, min(2, len(other_categories)), replace=False):
            wrong_jd = job_descriptions[wrong_category]
            wrong_score = calculate_match_score(resume_text, wrong_jd)
            # Reduce score for wrong matches
            wrong_score = max(0, wrong_score - np.random.uniform(20, 40))
            
            training_data.append({
                'resume_text': resume_text,
                'jd_text': clean_text(wrong_jd),
                'match_score': wrong_score,
                'category': wrong_category
            })
    
    # Create DataFrame
    df_training = pd.DataFrame(training_data)
    print(f"Created {len(df_training)} training examples")
    
    # Split data
    train_df, test_df = train_test_split(df_training, test_size=0.2, random_state=42)
    train_df, val_df = train_test_split(train_df, test_size=0.2, random_state=42)
    
    # Save processed data
    train_df.to_csv('./data/train_data.csv', index=False)
    val_df.to_csv('./data/val_data.csv', index=False)
    test_df.to_csv('./data/test_data.csv', index=False)
    
    print(f"Training data: {len(train_df)} samples")
    print(f"Validation data: {len(val_df)} samples")
    print(f"Test data: {len(test_df)} samples")
    
    # Data analysis
    print("\nData Analysis:")
    print(f"Match score range: {df_training['match_score'].min():.2f} - {df_training['match_score'].max():.2f}")
    print(f"Average match score: {df_training['match_score'].mean():.2f}")
    
    # Plot distribution
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.hist(df_training['match_score'], bins=20, edgecolor='black')
    plt.xlabel('Match Score')
    plt.ylabel('Frequency')
    plt.title('Distribution of Match Scores')
    
    plt.subplot(1, 2, 2)
    category_counts = df_training['category'].value_counts()
    plt.pie(category_counts.values, labels=category_counts.index, autopct='%1.1f%%')
    plt.title('Distribution of Job Categories')
    
    plt.tight_layout()
    plt.savefig('./results/data_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Data preprocessing completed!")
    print("Next: Run 3_model_training.py")

if __name__ == "__main__":
    preprocess_data()