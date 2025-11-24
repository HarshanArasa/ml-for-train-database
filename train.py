from database_matcher import DatabaseMatcher, create_sample_database
import pandas as pd

def train_and_save_model(dataframe=None, model_name='trained_model.joblib'):
    matcher = DatabaseMatcher()
    
    if dataframe is None:
        print("Using sample data...")
        dataframe = create_sample_database()
    
    matcher.train(dataframe)
    matcher.save_model(model_name)
    print(f"Model trained and saved as {model_name}")
    return model_name

# Train with sample data
if __name__ == "__main__":
    train_and_save_model()