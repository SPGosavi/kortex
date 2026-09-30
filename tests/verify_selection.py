import sys
import os
import shutil
import pandas as pd
import numpy as np
import joblib

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from DynamicML.automl_engine import AutoMLEngine

def test_selection_flow():
    print("Creating dummy dataset...")
    df = pd.DataFrame({
        'feature1': np.random.rand(50),
        'target': np.random.randint(0, 2, 50)
    })
    
    print("1. Training Engine...")
    engine = AutoMLEngine(target_column='target')
    engine.train(df)
    
    print("2. Saving Temporary Models...")
    temp_dir = 'tests/temp_models'
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
        
    metadata = engine.save_temporary_models(temp_dir)
    print("Temp Metadata:", [m['name'] for m in metadata['models']])
    
    # Check if files exist
    if not os.path.exists(os.path.join(temp_dir, "metadata.pkl")):
        print("FAIL: Metadata not saved.")
        return
        
    print("3. Simulating Selection (Selecting a stored model)...")
    # Simulate user picking the first model
    selected_model_info = metadata['models'][0]
    selected_name = selected_model_info['name']
    print(f"User selected: {selected_name}")
    
    # Load it back
    model_path = os.path.join(temp_dir, selected_model_info['filename'])
    if not os.path.exists(model_path):
        print(f"FAIL: Model file {model_path} not found.")
        return
        
    model = joblib.load(model_path)
    print(f"Loaded {type(model)}")
    
    print("Selection Flow Test Passed!")
    
    # Cleanup
    shutil.rmtree(temp_dir)

if __name__ == "__main__":
    test_selection_flow()
