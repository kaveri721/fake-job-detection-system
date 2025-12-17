"""
================================================================================
FAKE JOB POST DETECTION SYSTEM
Milestone 1: Data Preprocessing & Exploration

Author: Kaveri
Date: Nov 2025
================================================================================
"""

# ===== 1. Import Libraries =====
import pandas as pd
import numpy as np
import re
import os
import warnings

from collections import Counter

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

warnings.filterwarnings('ignore')

# Download required NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# ===== 2. Main Processing Class =====

class FakeJobDataProcessor:
    def __init__(self, data_path=None):
        self.data_path = data_path
        self.df = None
        self.df_processed = None
        self.tfidf_vectorizer = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_matrix = None

        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.custom_stop_words = {'job', 'work', 'company', 'position', 'apply', 'experience',
                                  'candidate', 'role', 'opportunity', 'team', 'looking'}
        self.stop_words.update(self.custom_stop_words)

    def load_data(self):
        print("\nSTEP 1: LOADING DATA")
        if self.data_path and os.path.exists(self.data_path):
            self.df = pd.read_csv(self.data_path)
            print(f"✓ Loaded dataset from {self.data_path}")
        else:
            print("✓ Creating sample dataset for demonstration...")
            self.df = self._create_sample_data()

        print(f"✓ Dataset shape: {self.df.shape}")
        print(f"✓ Columns: {list(self.df.columns)}")
        return self.df

    def _create_sample_data(self):
        np.random.seed(42)
        # Real jobs (examples)
        real_jobs = [
            {'title': 'Senior Software Engineer', 'location': 'San Francisco, CA',
             'department': 'Engineering', 'company_profile': 'Leading tech company.', 
             'description': 'Experienced engineer needed for scalable backend systems.',
             'requirements': 'BS in CS, 5+ years experience.', 'benefits': 'Competitive salary, remote work.', 
             'employment_type': 'Full-time', 'required_experience': 'Mid-Senior level', 'required_education': "Bachelor's Degree", 
             'industry': 'IT', 'function': 'Engineering', 'fraudulent': 0 },
            {'title': 'Marketing Manager', 'location': 'New York, NY', 
             'department': 'Marketing', 'company_profile': 'Fortune 500 retailer.', 
             'description': 'Lead marketing strategies, manage team.', 
             'requirements': 'MBA, 7+ years experience.', 'benefits': 'Bonus, growth.', 
             'employment_type': 'Full-time', 'required_experience': 'Director', 'required_education': "Master's Degree", 
             'industry': 'Retail', 'function': 'Marketing', 'fraudulent': 0 }
            # (add more as needed, loop below multiplies)
        ]
        fake_jobs = [
            {'title': 'Work From Home - Earn $5000 Weekly!!!', 'location': 'Anywhere', 
             'department': '', 'company_profile': '', 
             'description': 'AMAZING OPPORTUNITY!!! Make money from home! No experience needed! Send bank details.',
             'requirements': 'None', 'benefits': 'UNLIMITED INCOME!!!', 
             'employment_type': 'Contract', 'required_experience': 'Not Applicable', 'required_education': 'Unspecified', 
             'industry': '', 'function': '', 'fraudulent': 1 }
            # (add more as needed, loop below multiplies)
        ]

        all_jobs = []
        for i in range(15):
            for job in real_jobs:
                job_copy = job.copy()
                if i % 3 == 0:
                    job_copy['location'] = np.random.choice(['Boston, MA', 'Denver, CO', 'Miami, FL', 'Portland, OR'])
                all_jobs.append(job_copy)
        for i in range(3):
            for job in fake_jobs:
                job_copy = job.copy()
                all_jobs.append(job_copy)
        df = pd.DataFrame(all_jobs)
        df['job_id'] = range(1, len(df) + 1)
        cols = ['job_id', 'title', 'location', 'department', 'company_profile', 'description', 'requirements',
                'benefits', 'employment_type', 'required_experience', 'required_education', 'industry', 'function', 'fraudulent']
        df = df[cols]
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"  → Created {len(df)} sample job postings. Real jobs: {len(df[df['fraudulent']==0])}, Fake jobs: {len(df[df['fraudulent']==1])}")
        return df

    def explore_data(self):
        print("\nSTEP 2: EXPLORATORY DATA ANALYSIS")
        print(f"Total samples: {len(self.df)}")
        print(f"Total features: {len(self.df.columns)}")
        target_counts = self.df['fraudulent'].value_counts()
        print(f"Real jobs (0): {target_counts.get(0, 0)} ({target_counts.get(0, 0)/len(self.df)*100:.1f}%)")
        print(f"Fake jobs (1): {target_counts.get(1, 0)} ({target_counts.get(1, 0)/len(self.df)*100:.1f}%)")

        missing = self.df.isnull().sum()
        missing_pct = (missing / len(self.df) * 100).round(2)
        missing_df = pd.DataFrame({'Missing': missing, 'Percentage': missing_pct})
        missing_df = missing_df[missing_df['Missing'] > 0].sort_values('Missing', ascending=False)
        print("\n--- Missing Values ---")
        if len(missing_df) > 0:
            print(missing_df)
        else:
            print("No missing values found!")

        print("\n--- Text Length Analysis ---")
        text_cols = ['title', 'description', 'requirements', 'company_profile']
        for col in text_cols:
            if col in self.df.columns:
                self.df[f'{col}_length'] = self.df[col].fillna('').str.len()
                mean_len = self.df[f'{col}_length'].mean()
                print(f"{col}: avg length = {mean_len:.0f} characters")

        if 'employment_type' in self.df.columns:
            print("\n--- Employment Type Distribution ---")
            print(self.df['employment_type'].value_counts())

        self._create_visualizations()
        return self.df

    def _create_visualizations(self):
        print("\n--- Creating Visualizations ---")
        fig = plt.figure(figsize=(16, 12))
        ax1 = fig.add_subplot(2, 3, 1)
        colors = ['#2ecc71', '#e74c3c']
        target_counts = self.df['fraudulent'].value_counts()
        bars = ax1.bar(['Real', 'Fake'], [target_counts.get(0, 0), target_counts.get(1, 0)], color=colors)
        ax1.set_title('Job Post Distribution', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Count')
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height, f'{int(height)}', ha='center', va='bottom')
        ax2 = fig.add_subplot(2, 3, 2)
        if 'description_length' in self.df.columns:
            real_lens = self.df[self.df['fraudulent']==0]['description_length']
            fake_lens = self.df[self.df['fraudulent']==1]['description_length']
            ax2.hist([real_lens, fake_lens], bins=20, label=['Real', 'Fake'], color=colors, alpha=0.7)
            ax2.set_title('Description Length Distribution', fontsize=12, fontweight='bold')
            ax2.set_xlabel('Character Count')
            ax2.set_ylabel('Frequency')
            ax2.legend()
        ax3 = fig.add_subplot(2, 3, 3)
        if 'employment_type' in self.df.columns:
            emp_fraud = pd.crosstab(self.df['employment_type'], self.df['fraudulent'])
            emp_fraud.plot(kind='bar', ax=ax3, color=colors)
            ax3.set_title('Employment Type by Status', fontsize=12, fontweight='bold')
            ax3.set_xlabel('Employment Type')
            ax3.set_ylabel('Count')
            ax3.legend(['Real', 'Fake'])
            ax3.tick_params(axis='x', rotation=45)
        ax4 = fig.add_subplot(2, 3, 4)
        real_text = ' '.join(self.df[self.df['fraudulent']==0]['description'].fillna('').tolist())
        if real_text.strip():
            wordcloud_real = WordCloud(width=400, height=300, background_color='white',
                                       colormap='Greens', max_words=50).generate(real_text)
            ax4.imshow(wordcloud_real, interpolation='bilinear')
            ax4.set_title('Word Cloud: Real Jobs', fontsize=12, fontweight='bold')
        ax4.axis('off')
        ax5 = fig.add_subplot(2, 3, 5)
        fake_text = ' '.join(self.df[self.df['fraudulent']==1]['description'].fillna('').tolist())
        if fake_text.strip():
            wordcloud_fake = WordCloud(width=400, height=300, background_color='white',
                                       colormap='Reds', max_words=50).generate(fake_text)
            ax5.imshow(wordcloud_fake, interpolation='bilinear')
            ax5.set_title('Word Cloud: Fake Jobs', fontsize=12, fontweight='bold')
        ax5.axis('off')
        ax6 = fig.add_subplot(2, 3, 6)
        text_cols = ['title', 'company_profile', 'description', 'requirements', 'benefits']
        text_cols = [c for c in text_cols if c in self.df.columns]
        missing_matrix = self.df[text_cols].isnull().astype(int)
        sns.heatmap(missing_matrix.T, cmap='YlOrRd', cbar=True, ax=ax6,
                   yticklabels=text_cols)
        ax6.set_title('Missing Data Pattern', fontsize=12, fontweight='bold')
        ax6.set_xlabel('Sample Index')
        plt.tight_layout()
        plt.savefig('eda_visualizations.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("✓ Saved visualizations to 'eda_visualizations.png'")

    def clean_text(self, text):
        if pd.isna(text) or text == '':
            return ''
        text = str(text).lower()
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        tokens = word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens
                  if token not in self.stop_words and len(token) > 2]
        return ' '.join(tokens)

    def preprocess_data(self):
        print("\nSTEP 3: TEXT PREPROCESSING")
        self.df_processed = self.df.copy()
        text_columns = ['title', 'company_profile', 'description', 'requirements', 'benefits']
        text_columns = [col for col in text_columns if col in self.df_processed.columns]
        print(f"Combining text from columns: {text_columns}")
        self.df_processed['combined_text'] = ''
        for col in text_columns:
            self.df_processed['combined_text'] += ' ' + self.df_processed[col].fillna('')
        print("Cleaning text data...")
        self.df_processed['cleaned_text'] = self.df_processed['combined_text'].apply(self.clean_text)
        sample_idx = self.df_processed[self.df_processed['fraudulent']==0].index[0]
        print(f"Original (truncated): {self.df_processed.loc[sample_idx, 'combined_text'][:200]}...")
        print(f"Cleaned (truncated): {self.df_processed.loc[sample_idx, 'cleaned_text'][:200]}...")
        self.df_processed['word_count'] = self.df_processed['cleaned_text'].str.split().str.len()
        print("\n--- Word Count Statistics ---")
        print(f"Average words (Real): {self.df_processed[self.df_processed['fraudulent']==0]['word_count'].mean():.0f}")
        print(f"Average words (Fake): {self.df_processed[self.df_processed['fraudulent']==1]['word_count'].mean():.0f}")
        empty_count = (self.df_processed['cleaned_text'] == '').sum()
        if empty_count > 0:
            print(f"\n⚠ Found {empty_count} empty texts after cleaning")
            self.df_processed = self.df_processed[self.df_processed['cleaned_text'] != '']
        print(f"\n✓ Preprocessing complete. Final dataset size: {len(self.df_processed)}")
        return self.df_processed

    def extract_features(self, max_features=3000):
        print("\nSTEP 4: FEATURE EXTRACTION (TF-IDF)")
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2), 
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )
        print(f"Extracting TF-IDF features (max_features={max_features})...")
        self.feature_matrix = self.tfidf_vectorizer.fit_transform(self.df_processed['cleaned_text'])
        print(f"✓ Feature matrix shape: {self.feature_matrix.shape}")
        print(f"✓ Number of features: {len(self.tfidf_vectorizer.get_feature_names_out())}")
        feature_names = self.tfidf_vectorizer.get_feature_names_out()
        avg_tfidf = np.array(self.feature_matrix.mean(axis=0)).flatten()
        top_indices = avg_tfidf.argsort()[-20:][::-1]
        print("\n--- Top 20 TF-IDF Features ---")
        for i, idx in enumerate(top_indices, 1):
            print(f"{i}. {feature_names[idx]}: {avg_tfidf[idx]:.4f}")
        return self.feature_matrix

    def prepare_train_test_split(self, test_size=0.2, random_state=42):
        print("\nSTEP 5: TRAIN/TEST SPLIT")
        X = self.feature_matrix
        y = self.df_processed['fraudulent'].values
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
        )
        print(f"✓ Training set size: {self.X_train.shape[0]} samples")
        print(f"✓ Testing set size: {self.X_test.shape[0]} samples")
        print(f"✓ Feature dimensions: {self.X_train.shape[1]}")
        print("\n--- Class Distribution ---")
        print(f"Training - Real: {sum(self.y_train==0)}, Fake: {sum(self.y_train==1)}")
        print(f"Testing  - Real: {sum(self.y_test==0)}, Fake: {sum(self.y_test==1)}")
        return self.X_train, self.X_test, self.y_train, self.y_test

    def save_processed_data(self, output_dir='processed_data'):
        print("\nSTEP 6: SAVING PROCESSED DATA")
        os.makedirs(output_dir, exist_ok=True)
        self.df_processed.to_csv(f'{output_dir}/processed_jobs.csv', index=False)
        print(f"✓ Saved processed data to '{output_dir}/processed_jobs.csv'")
        np.save(f'{output_dir}/X_train.npy', self.X_train.toarray())
        np.save(f'{output_dir}/X_test.npy', self.X_test.toarray())
        np.save(f'{output_dir}/y_train.npy', self.y_train)
        np.save(f'{output_dir}/y_test.npy', self.y_test)
        print(f"✓ Saved train/test splits to '{output_dir}/'")
        import pickle
        with open(f'{output_dir}/tfidf_vectorizer.pkl', 'wb') as f:
            pickle.dump(self.tfidf_vectorizer, f)
        print(f"✓ Saved TF-IDF vectorizer to '{output_dir}/tfidf_vectorizer.pkl'")
        print("\n✓ All data saved successfully!")
        return output_dir

    def generate_report(self):
        print("\nMILESTONE 1 SUMMARY REPORT")
        report = f'''
╔══════════════════════════════════════════════════╗
║       FAKE JOB DETECTION - MILESTONE 1 COMPLETE ║
╚══════════════════════════════════════════════════╝

Total samples: {len(self.df_processed)}
Real job posts: {sum(self.df_processed['fraudulent']==0)}
Fake job posts: {sum(self.df_processed['fraudulent']==1)}
Class imbalance: {sum(self.df_processed['fraudulent']==0)/sum(self.df_processed['fraudulent']==1):.1f}:1

Preprocessing applied:
- Lowercase conversion
- HTML/URL/email removal
- Special character removal
- Stop word removal
- Lemmatization

Feature extraction: TF-IDF, {self.feature_matrix.shape[1]} features
Train-test splits: {self.X_train.shape[0]} train, {self.X_test.shape[0]} test (stratified)
Artifacts saved to 'processed_data/' folder.
Ready for Milestone 2: Model Training
        '''
        print(report)
        with open('milestone1_report.txt', 'w', encoding='utf-8') as f:
            f.write(report)
        print("Report saved to 'milestone1_report.txt'")

# ===== 3. Main Execution =====
def main():
    print("\nFAKE JOB POST DETECTION SYSTEM")
    print("Milestone 1: Data Preprocessing & Exploration")
    processor = FakeJobDataProcessor()
    processor.load_data()
    processor.explore_data()
    processor.preprocess_data()
    processor.extract_features(max_features=3000)
    processor.prepare_train_test_split(test_size=0.2)
    processor.save_processed_data()
    processor.generate_report()
    print("\nMILESTONE 1 COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    processor = main()
