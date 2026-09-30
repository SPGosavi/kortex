import sys
import os
import pandas as pd
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from DynamicML.automl_engine import AutoMLEngine

def test_automl():
    print("Creating dummy dataset...")
    df = pd.DataFrame({
        'feature1': np.random.rand(100),
        'feature2': np.random.randint(0, 100, 100),
        'category': np.random.choice(['A', 'B', 'C'], 100),
        'target': np.random.randint(0, 2, 100) # Classification
    })
    
    print("Testing AutoMLEngine (Classification)...")
    engine = AutoMLEngine(target_column='target')
    engine.train(df)
    
    print("Saving model...")
    os.makedirs('tests/models', exist_ok=True)
    metadata = engine.save_model('tests/models/test_automl')
    
    print("Metadata:", metadata)
    
    if metadata['feature_names'] != ['feature1', 'feature2', 'category']:
        print("FAIL: Feature names do not match!")
        sys.exit(1)
        
    print("AutoML Engine Test Passed!")

    # Cleanup is optional, but let's leave artifacts for inspection if needed.

if __name__ == "__main__":
    test_automl()
