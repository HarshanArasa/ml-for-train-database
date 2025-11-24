import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import re
import sqlite3
from fuzzywuzzy import fuzz, process
import joblib
import os

class DatabaseMatcher:
    def __init__(self, database_path=None):
        self.vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 3))
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.database_path = database_path
        self.is_trained = False
        
    def preprocess_text(self, text):
        """Clean and normalize text data"""
        if pd.isna(text):
            return ""
        text = str(text).lower().strip()
        text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
        text = re.sub(r'\s+', ' ', text)  # Remove extra spaces
        return text
    
    def create_training_data(self, df):
        """Prepare training data with features for matching"""
        features = []
        labels = []
        
        print("Creating training examples...")
        # Create positive and negative examples
        for i in range(min(1000, len(df))):  # Limit for performance
            # Positive examples (same record)
            row = df.iloc[i]
            features.append(self.extract_features(row, row))
            labels.append(1)
            
            # Negative examples (different records)
            if i < len(df) - 1:
                other_row = df.iloc[(i + 1) % len(df)]
                features.append(self.extract_features(row, other_row))
                labels.append(0)
                
        return np.array(features), np.array(labels)
    
    def extract_features(self, record1, record2):
        """Extract similarity features between two records"""
        features = []
        
        # Text similarity for each field
        for field in ['name', 'address', 'phone']:
            if field in record1 and field in record2:
                text1 = self.preprocess_text(record1[field])
                text2 = self.preprocess_text(record2[field])
                
                # Multiple similarity measures
                features.extend([
                    fuzz.ratio(text1, text2) / 100.0,
                    fuzz.partial_ratio(text1, text2) / 100.0,
                    fuzz.token_sort_ratio(text1, text2) / 100.0,
                    fuzz.token_set_ratio(text1, text2) / 100.0,
                ])
            else:
                # Pad with zeros if field doesn't exist
                features.extend([0, 0, 0, 0])
        
        return features
    
    def train(self, database_df):
        """Train the matching model"""
        print("Preparing training data...")
        X, y = self.create_training_data(database_df)
        
        print(f"Training on {len(X)} examples...")
        self.classifier.fit(X, y)
        self.is_trained = True
        
        # Fit TF-IDF on all text data for fuzzy matching
        all_text = []
        for field in ['name', 'address']:
            if field in database_df.columns:
                all_text.extend(database_df[field].astype(str).tolist())
        
        if all_text:
            self.vectorizer.fit(all_text)
        self.database_df = database_df.copy()
        
        print("Training completed!")
    
    def find_matches(self, input_data, threshold=0.6, top_n=5):
        """Find the best matches for input data"""
        if not self.is_trained:
            raise ValueError("Model must be trained first!")
        
        matches = []
        
        for _, db_record in self.database_df.iterrows():
            features = self.extract_features(input_data, db_record)
            similarity_score = self.classifier.predict_proba([features])[0][1]
            
            if similarity_score > threshold:
                matches.append((db_record, similarity_score))
        
        # Sort by score and return top N
        matches.sort(key=lambda x: x[1], reverse=True)
        return matches[:top_n]
    
    def search_database(self, query, search_fields=['name', 'address'], top_n=5):
        """Search database using fuzzy matching"""
        results = []
        
        for _, record in self.database_df.iterrows():
            score = 0
            matches = 0
            
            for field in search_fields:
                if field in record and field in query:
                    field_score = fuzz.partial_ratio(
                        self.preprocess_text(str(query[field])),
                        self.preprocess_text(str(record[field]))
                    ) / 100.0
                    score += field_score
                    matches += 1
            
            if matches > 0:
                avg_score = score / matches
                if avg_score > 0.5:  # Lower threshold for fuzzy search
                    results.append((record, avg_score))
        
        # Sort by score and return top results
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_n]

    def save_model(self, filepath='database_matcher_model.joblib'):
        """Save trained model"""
        if not self.is_trained:
            raise ValueError("No trained model to save!")
        
        model_data = {
            'classifier': self.classifier,
            'vectorizer': self.vectorizer,
            'database_df': self.database_df,
            'is_trained': self.is_trained
        }
        joblib.dump(model_data, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='database_matcher_model.joblib'):
        """Load trained model"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file {filepath} not found!")
        
        model_data = joblib.load(filepath)
        self.classifier = model_data['classifier']
        self.vectorizer = model_data['vectorizer']
        self.database_df = model_data['database_df']
        self.is_trained = model_data['is_trained']
        print(f"Model loaded from {filepath}")

# Sample database creation
def create_sample_database():
    """Create a sample database for testing"""
    data = {
        'name': [
            'John Smith', 'Jane Doe', 'Robert Johnson', 'Alice Brown',
            'Michael Davis', 'Sarah Wilson', 'David Miller', 'Lisa Taylor',
            'James Wilson', 'Mary Johnson'
        ],
        'address': [
            '123 Main St, New York, NY', '456 Oak Ave, Los Angeles, CA',
            '789 Pine Rd, Chicago, IL', '321 Elm St, Houston, TX',
            '654 Maple Dr, Phoenix, AZ', '987 Cedar Ln, Philadelphia, PA',
            '159 Birch Way, San Antonio, TX', '753 Spruce Ct, San Diego, CA',
            '222 Park Ave, Boston, MA', '333 River Rd, Seattle, WA'
        ],
        'phone': [
            '555-0101', '555-0102', '555-0103', '555-0104',
            '555-0105', '555-0106', '555-0107', '555-0108',
            '555-0109', '555-0110'
        ],
        'email': [
            'john.smith@email.com', 'jane.doe@email.com', 
            'robert.j@email.com', 'alice.brown@email.com',
            'm.davis@email.com', 'sarah.wilson@email.com',
            'david.miller@email.com', 'lisa.taylor@email.com',
            'james.wilson@email.com', 'mary.johnson@email.com'
        ]
    }
    return pd.DataFrame(data)

def demo_training_and_saving():
    """Demonstrate training and saving the model"""
    print("=== Database Matcher Demo ===")
    
    # Create sample database
    database_df = create_sample_database()
    print("Sample Database Created:")
    print(database_df[['name', 'address', 'phone']].head())
    
    # Initialize matcher
    matcher = DatabaseMatcher()
    
    # Train the model
    print("\nTraining the model...")
    matcher.train(database_df)
    
    # Save the model
    model_filename = 'my_database_matcher.joblib'
    matcher.save_model(model_filename)
    
    return model_filename

def demo_loading_and_searching(model_filename):
    """Demonstrate loading the model and searching"""
    print("\n=== Loading and Searching Demo ===")
    
    # Create a new matcher instance
    matcher = DatabaseMatcher()
    
    # Load the trained model
    matcher.load_model(model_filename)
    
    # Test cases
    test_cases = [
        {'name': 'Jon Smith', 'address': '123 Main Street NY'},  # Typo in name
        {'name': 'Jane D', 'address': '456 Oak'},  # Partial name and address
        {'name': 'Robert', 'address': 'Pine Road Chicago'},  # Different format
        {'name': 'Michael Davis', 'phone': '555-0105'},  # Using phone
    ]
    
    for i, test_input in enumerate(test_cases, 1):
        print(f"\n--- Test Case {i} ---")
        print(f"Searching for: {test_input}")
        
        # Method 1: ML-based matching
        print("\nML-Based Matches:")
        ml_matches = matcher.find_matches(test_input, threshold=0.5)
        
        if ml_matches:
            for record, score in ml_matches:
                print(f"Score: {score:.3f}")
                print(f"  Name: {record['name']}")
                print(f"  Address: {record['address']}")
                print(f"  Phone: {record['phone']}")
                print(f"  Email: {record['email']}")
        else:
            print("  No matches found with ML method")
        
        # Method 2: Fuzzy search
        print("\nFuzzy Search Matches:")
        fuzzy_matches = matcher.search_database(test_input)
        
        if fuzzy_matches:
            for record, score in fuzzy_matches:
                print(f"Score: {score:.3f}")
                print(f"  Name: {record['name']}")
                print(f"  Address: {record['address']}")
                print(f"  Phone: {record['phone']}")
        else:
            print("  No matches found with fuzzy search")

def demo_with_real_data(csv_file_path):
    """Demo with your own CSV data"""
    print(f"\n=== Using Real Data from {csv_file_path} ===")
    
    # Load your CSV data
    try:
        df = pd.read_csv(csv_file_path)
        print(f"Loaded data with {len(df)} records")
        print("Columns:", df.columns.tolist())
        
        # Initialize and train
        matcher = DatabaseMatcher()
        matcher.train(df)
        
        # Save model
        model_name = os.path.basename(csv_file_path).replace('.csv', '_model.joblib')
        matcher.save_model(model_name)
        
        print(f"Model trained and saved as {model_name}")
        return matcher
        
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return None

def interactive_search(model_filename):
    """Interactive search interface"""
    matcher = DatabaseMatcher()
    matcher.load_model(model_filename)
    
    print("\n=== Interactive Search ===")
    print("Enter search criteria (press Enter to skip a field)")
    print("Type 'quit' to exit")
    
    while True:
        print("\n" + "="*50)
        name = input("Name: ").strip()
        if name.lower() == 'quit':
            break
            
        address = input("Address: ").strip()
        if address.lower() == 'quit':
            break
            
        phone = input("Phone: ").strip()
        if phone.lower() == 'quit':
            break
        
        # Build query
        query = {}
        if name: query['name'] = name
        if address: query['address'] = address
        if phone: query['phone'] = phone
        
        if not query:
            print("Please enter at least one search field")
            continue
        
        print(f"\nSearching for: {query}")
        
        # Perform search
        matches = matcher.find_matches(query, threshold=0.3)
        
        if matches:
            print(f"Found {len(matches)} matches:")
            for i, (record, score) in enumerate(matches, 1):
                print(f"\n{i}. Match Score: {score:.3f}")
                print(f"   Name: {record['name']}")
                print(f"   Address: {record['address']}")
                print(f"   Phone: {record['phone']}")
                if 'email' in record:
                    print(f"   Email: {record['email']}")
        else:
            print("No matches found")

if __name__ == "__main__":
    # Option 1: Run with sample data
    print("Choose an option:")
    print("1. Run demo with sample data")
    print("2. Use with your own CSV file")
    print("3. Load existing model and search")
    
    choice = input("Enter choice (1/2/3): ").strip()
    
    if choice == "1":
        # Demo with sample data
        model_file = demo_training_and_saving()
        demo_loading_and_searching(model_file)
        interactive_search(model_file)
        
    elif choice == "2":
        # Use with your CSV file
        csv_path = input("Enter path to your CSV file: ").strip()
        if os.path.exists(csv_path):
            demo_with_real_data(csv_path)
        else:
            print("File not found!")
            
    elif choice == "3":
        # Load existing model
        model_path = input("Enter path to your model file: ").strip()
        if os.path.exists(model_path):
            interactive_search(model_path)
        else:
            print("Model file not found!")
    else:
        print("Invalid choice!")