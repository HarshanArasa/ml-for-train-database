import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import re
import joblib
import os
from fuzzywuzzy import fuzz
import warnings
warnings.filterwarnings('ignore')

class UniversalDatabaseMatcher:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 3))
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False
        self.database_fields = []
        
    def preprocess_text(self, text):
        """Clean and normalize text data"""
        if pd.isna(text) or text is None:
            return ""
        text = str(text).lower().strip()
        text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
        text = re.sub(r'\s+', ' ', text)  # Remove extra spaces
        return text
    
    def extract_features_from_any_input(self, input_data, db_record):
        """Extract features from any input combination"""
        features = []
        
        # Get all possible fields from both records
        all_fields = set(input_data.keys()) | set(db_record.keys())
        
        for field in all_fields:
            input_val = input_data.get(field, "")
            db_val = db_record.get(field, "")
            
            input_clean = self.preprocess_text(input_val)
            db_clean = self.preprocess_text(db_val)
            
            # Calculate multiple similarity scores
            if input_clean and db_clean:
                features.extend([
                    fuzz.ratio(input_clean, db_clean) / 100.0,
                    fuzz.partial_ratio(input_clean, db_clean) / 100.0,
                    fuzz.token_sort_ratio(input_clean, db_clean) / 100.0,
                    fuzz.token_set_ratio(input_clean, db_clean) / 100.0,
                ])
            else:
                features.extend([0, 0, 0, 0])
                
        return features
    
    def create_training_pairs(self, df):
        """Create training pairs from database"""
        features = []
        labels = []
        
        print("Creating training pairs...")
        
        # Create positive and negative examples
        for i in range(min(1000, len(df))):
            record = df.iloc[i]
            
            # Simulate different input scenarios
            scenarios = self.generate_input_scenarios(record)
            
            for scenario in scenarios:
                # Positive example
                features.append(self.extract_features_from_any_input(scenario, record))
                labels.append(1)
                
                # Negative example (different record)
                if i < len(df) - 1:
                    other_record = df.iloc[(i + 1) % len(df)]
                    features.append(self.extract_features_from_any_input(scenario, other_record))
                    labels.append(0)
        
        return np.array(features), np.array(labels)
    
    def generate_input_scenarios(self, record):
        """Generate various input scenarios from a complete record"""
        scenarios = []
        
        # Single field inputs
        for field in record.index:
            if pd.notna(record[field]) and record[field] != "":
                scenarios.append({field: record[field]})
        
        # Multiple field combinations
        field_combinations = [
            ['name', 'address'],
            ['name', 'phone'],
            ['address', 'phone'],
            ['name', 'email'],
            ['phone', 'email']
        ]
        
        for combo in field_combinations:
            scenario = {}
            for field in combo:
                if field in record and pd.notna(record[field]):
                    scenario[field] = record[field]
            if scenario:
                scenarios.append(scenario)
        
        # Add partial information scenarios
        text_fields = [f for f in record.index if isinstance(record[f], str)]
        for field in text_fields:
            if pd.notna(record[field]) and len(record[field]) > 10:
                # Use first part of the text
                partial_text = record[field][:len(record[field])//2]
                scenarios.append({field: partial_text})
                
                # Use keywords (split and take first few words)
                words = record[field].split()
                if len(words) > 2:
                    keyword_text = ' '.join(words[:2])
                    scenarios.append({field: keyword_text})
        
        return scenarios
    
    def train(self, database_df):
        """Train the matching model"""
        self.database_df = database_df.copy()
        self.database_fields = database_df.columns.tolist()
        
        print("Preparing training data...")
        X, y = self.create_training_pairs(database_df)
        
        print(f"Training model on {len(X)} examples...")
        self.classifier.fit(X, y)
        self.is_trained = True
        
        print("Training completed!")
        print(f"Database contains {len(database_df)} records")
        print(f"Available fields: {self.database_fields}")
    
    def search(self, input_data, top_n=5, threshold=0.1):
        """Search database with any input data"""
        if not self.is_trained:
            raise ValueError("Model not trained! Call train() first.")
        
        # Clean input data
        clean_input = {}
        for key, value in input_data.items():
            if value is not None and str(value).strip():
                clean_input[key] = str(value).strip()
        
        if not clean_input:
            return []
        
        print(f"Searching with: {list(clean_input.keys())}")
        
        matches = []
        
        # Compare with every record in database
        for idx, db_record in self.database_df.iterrows():
            features = self.extract_features_from_any_input(clean_input, db_record)
            similarity_score = self.classifier.predict_proba([features])[0][1]
            
            if similarity_score >= threshold:
                record_dict = db_record.to_dict()
                record_dict['_id'] = idx  # Add index for reference
                matches.append((record_dict, similarity_score))
        
        # Sort by score and return top N
        matches.sort(key=lambda x: x[1], reverse=True)
        return matches[:top_n]
    
    def fuzzy_search(self, input_data, top_n=5):
        """Alternative fuzzy search method"""
        clean_input = {}
        for key, value in input_data.items():
            if value is not None and str(value).strip():
                clean_input[key] = str(value).strip()
        
        if not clean_input:
            return []
        
        results = []
        
        for idx, record in self.database_df.iterrows():
            total_score = 0
            field_count = 0
            
            for field, input_value in clean_input.items():
                if field in record:
                    db_value = str(record[field])
                    input_clean = self.preprocess_text(input_value)
                    db_clean = self.preprocess_text(db_value)
                    
                    if input_clean and db_clean:
                        # Use best fuzzy matching score
                        scores = [
                            fuzz.ratio(input_clean, db_clean),
                            fuzz.partial_ratio(input_clean, db_clean),
                            fuzz.token_sort_ratio(input_clean, db_clean),
                            fuzz.token_set_ratio(input_clean, db_clean)
                        ]
                        field_score = max(scores) / 100.0
                        total_score += field_score
                        field_count += 1
            
            if field_count > 0:
                avg_score = total_score / field_count
                if avg_score > 0.3:
                    record_dict = record.to_dict()
                    record_dict['_id'] = idx
                    results.append((record_dict, avg_score))
        
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_n]
    
    def hybrid_search(self, input_data, top_n=5):
        """Combine ML and fuzzy search for best results"""
        ml_results = self.search(input_data, top_n=top_n*2, threshold=0.05)
        fuzzy_results = self.fuzzy_search(input_data, top_n=top_n*2)
        
        # Combine results
        all_matches = {}
        
        for record, score in ml_results:
            record_id = record.get('_id', id(record))
            if record_id not in all_matches or score > all_matches[record_id][1]:
                all_matches[record_id] = (record, score)
        
        for record, score in fuzzy_results:
            record_id = record.get('_id', id(record))
            if record_id not in all_matches or score > all_matches[record_id][1]:
                all_matches[record_id] = (record, score)
        
        # Return top N sorted by score
        final_results = sorted(all_matches.values(), key=lambda x: x[1], reverse=True)
        return final_results[:top_n]
    
    def save_model(self, filepath):
        """Save trained model"""
        if not self.is_trained:
            raise ValueError("No trained model to save!")
        
        model_data = {
            'classifier': self.classifier,
            'vectorizer': self.vectorizer,
            'database_df': self.database_df,
            'database_fields': self.database_fields,
            'is_trained': self.is_trained
        }
        joblib.dump(model_data, filepath)
        print(f"✅ Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load trained model"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file {filepath} not found!")
        
        model_data = joblib.load(filepath)
        self.classifier = model_data['classifier']
        self.vectorizer = model_data['vectorizer']
        self.database_df = model_data['database_df']
        self.database_fields = model_data['database_fields']
        self.is_trained = model_data['is_trained']
        print(f"✅ Model loaded from {filepath}")
        print(f"📊 Database has {len(self.database_df)} records")
        print(f"🎯 Available fields: {self.database_fields}")

def create_sample_database():
    """Create sample database for testing"""
    data = {
        'name': [
            'John Smith', 'Jane Doe', 'Robert Johnson', 'Alice Brown',
            'Michael Davis', 'Sarah Wilson', 'David Miller', 'Lisa Taylor'
        ],
        'address': [
            '123 Main St, New York, NY', '456 Oak Ave, Los Angeles, CA',
            '789 Pine Rd, Chicago, IL', '321 Elm St, Houston, TX',
            '654 Maple Dr, Phoenix, AZ', '987 Cedar Ln, Philadelphia, PA',
            '159 Birch Way, San Antonio, TX', '753 Spruce Ct, San Diego, CA'
        ],
        'phone': [
            '555-0101', '555-0102', '555-0103', '555-0104',
            '555-0105', '555-0106', '555-0107', '555-0108'
        ],
        'email': [
            'john.smith@email.com', 'jane.doe@email.com', 
            'robert.j@email.com', 'alice.brown@email.com',
            'm.davis@email.com', 'sarah.wilson@email.com',
            'david.miller@email.com', 'lisa.taylor@email.com'
        ],
        'company': [
            'ABC Corp', 'XYZ Ltd', 'Global Solutions', 'Tech Innovations',
            'Data Systems', 'Web Services', 'Cloud Tech', 'Digital Solutions'
        ]
    }
    return pd.DataFrame(data)

def train_and_save_model(csv_file=None, model_name='database_matcher.joblib'):
    """Train model with data and save it"""
    if csv_file and os.path.exists(csv_file):
        print(f"📁 Loading data from {csv_file}")
        df = pd.read_csv(csv_file)
    else:
        print("📝 Using sample data for training")
        df = create_sample_database()
    
    print(f"📊 Training on {len(df)} records...")
    matcher = UniversalDatabaseMatcher()
    matcher.train(df)
    matcher.save_model(model_name)
    return matcher

def interactive_search(model_path='database_matcher.joblib'):
    """Interactive search interface"""
    if not os.path.exists(model_path):
        print("❌ Model not found. Training new model...")
        matcher = train_and_save_model(model_name=model_path)
    else:
        matcher = UniversalDatabaseMatcher()
        matcher.load_model(model_path)
    
    print("\n" + "="*60)
    print("🔍 UNIVERSAL DATABASE SEARCH")
    print("="*60)
    print("Enter any information you have (press Enter to skip)")
    print("Type 'quit' to exit")
    print("Available fields:", matcher.database_fields)
    
    while True:
        print("\n" + "-"*40)
        input_data = {}
        
        # Get input for all possible fields
        for field in matcher.database_fields:
            value = input(f"{field.capitalize()}: ").strip()
            if value.lower() == 'quit':
                print("👋 Goodbye!")
                return
            if value:
                input_data[field] = value
        
        if not input_data:
            print("❌ Please enter at least one field")
            continue
        
        print(f"\n🔎 Searching with: {input_data}")
        print("Please wait...")
        
        # Perform search
        results = matcher.hybrid_search(input_data, top_n=3)
        
        if results:
            print(f"\n✅ Found {len(results)} matches:")
            for i, (record, score) in enumerate(results, 1):
                print(f"\n🎯 Match #{i} (Confidence: {score:.1%})")
                print("-" * 30)
                for field in matcher.database_fields:
                    if field in record and record[field]:
                        print(f"  {field.capitalize()}: {record[field]}")
        else:
            print("\n❌ No matches found. Try different search terms.")

def batch_search(model_path, search_list):
    """Search multiple queries at once"""
    matcher = UniversalDatabaseMatcher()
    matcher.load_model(model_path)
    
    results = []
    for query in search_list:
        matches = matcher.hybrid_search(query, top_n=1)
        if matches:
            best_match, score = matches[0]
            results.append({
                'query': query,
                'match': best_match,
                'confidence': score
            })
        else:
            results.append({
                'query': query,
                'match': None,
                'confidence': 0
            })
    
    return results

# Quick usage examples
if __name__ == "__main__":
    print("Universal Database Matcher")
    print("1. Train new model")
    print("2. Interactive search")
    print("3. Quick test")
    
    choice = input("Choose option (1/2/3): ").strip()
    
    if choice == "1":
        csv_file = input("Enter CSV file path (or press Enter for sample data): ").strip()
        if csv_file and os.path.exists(csv_file):
            train_and_save_model(csv_file)
        else:
            train_and_save_model()
            
    elif choice == "2":
        model_path = input("Enter model path (or press Enter for default): ").strip()
        if not model_path:
            model_path = 'database_matcher.joblib'
        interactive_search(model_path)
        
    elif choice == "3":
        # Quick demonstration
        print("\n🚀 Quick Demonstration")
        matcher = train_and_save_model(model_name='demo_model.joblib')
        
        test_queries = [
            {'name': 'john'},  # Just first name
            {'phone': '555-0101'},  # Just phone
            {'address': 'main st'},  # Partial address
            {'name': 'michael', 'company': 'data'},  # Multiple fields
            {'email': 'jane.doe'},  # Partial email
        ]
        
        for query in test_queries:
            print(f"\n🔍 Query: {query}")
            results = matcher.hybrid_search(query, top_n=1)
            if results:
                record, score = results[0]
                print(f"✅ Match ({(score*100):.1f}%): {record['name']} - {record['phone']}")
            else:
                print("❌ No match found")