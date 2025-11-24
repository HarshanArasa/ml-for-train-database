from database_matcher import DatabaseMatcher

def search_with_model(model_path, search_query):
    matcher = DatabaseMatcher()
    matcher.load_model(model_path)
    
    results = matcher.find_matches(search_query)
    
    print(f"Search results for: {search_query}")
    for record, score in results:
        print(f"\nScore: {score:.3f}")
        print(f"Name: {record['name']}")
        print(f"Address: {record['address']}")
        print(f"Phone: {record['phone']}")
        if 'email' in record:
            print(f"Email: {record['email']}")

# Example usage
if __name__ == "__main__":
    search_query = {'name': 'John Smith', 'address': '123 Main St'}
    search_with_model('trained_model.joblib', search_query)