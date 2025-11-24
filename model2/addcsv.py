from flexible_matcher import UniversalDatabaseMatcher
import pandas as pd

def simple_usage():
    """Simple example of how to use the matcher"""
    
    # Method 1: Use with your own CSV data
    def use_with_your_data():
        # Load your CSV
        your_data = pd.read_csv('your_database.csv')
        
        # Create and train matcher
        matcher = UniversalDatabaseMatcher()
        matcher.train(your_data)
        
        # Save for future use
        matcher.save_model('my_database_model.joblib')
        
        return matcher
    
    # Method 2: Load existing model and search
    def search_existing_model():
        matcher = UniversalDatabaseMatcher()
        matcher.load_model('my_database_model.joblib')
        
        # Search with any input
        results = matcher.hybrid_search({
            'name': 'john',  # Can be partial
            'city': 'new york'  # Any field from your database
        })
        
        # Display results
        for record, confidence in results:
            print(f"Match ({confidence:.1%} confidence):")
            for field, value in record.items():
                if field != '_id' and value:
                    print(f"  {field}: {value}")
            print()
    
    # Method 3: One-time quick search
    def quick_search(csv_file, search_terms):
        """Quick search without saving model"""
        data = pd.read_csv(csv_file)
        matcher = UniversalDatabaseMatcher()
        matcher.train(data)
        
        results = matcher.hybrid_search(search_terms)
        return results

# Example: How to integrate in your application
class YourApplication:
    def __init__(self, model_path='database_model.joblib'):
        self.matcher = UniversalDatabaseMatcher()
        self.matcher.load_model(model_path)
    
    def find_customer(self, **search_terms):
        """Find customer by any criteria"""
        results = self.matcher.hybrid_search(search_terms, top_n=5)
        
        customers = []
        for record, confidence in results:
            customers.append({
                'data': record,
                'confidence': confidence
            })
        
        return customers
    
    def auto_complete_search(self, partial_data):
        """For auto-complete/search-as-you-type functionality"""
        return self.matcher.hybrid_search(partial_data, top_n=10)

if __name__ == "__main__":
    # Quick start
    from flexible_matcher import interactive_search
    interactive_search()