import pandas as pd
import numpy as np
import json
from io import StringIO

def test_json_storage_logic():
    print("--- Testing JSON Storage Logic ---")
    # 1. Simulate DataFrame with potential edge cases
    data = {
        'Brand': ['Apple', 'Banana', 'Finance', 'Nana'], 
        'Price': [1200, 900, np.nan, 500],
        'Category': ['Fruit', 'Fruit', 'Business', 'Bread']
    }
    df = pd.DataFrame(data)
    print("Original DataFrame:")
    print(df)
    
    # 2. Simulate NEW logic: df.to_json()
    # Default orient is 'columns' which matches the structure of to_dict roughly but in JSON
    storage_string = df.to_json()
    print(f"\nStored JSON (Simulated): {storage_string}")
    
    # 3. Simulate retrieval logic: pd.read_json()
    try:
        # Load from JSON string
        # using StringIO because read_json expects path or buffer-like, or string (if valid json)
        df_retrieved = pd.read_json(StringIO(storage_string))
        
        print("\nRetrieved DataFrame:")
        print(df_retrieved)
        
        # Check for corruption
        if 'Banana' in df_retrieved['Brand'].values:
            print("\nSUCCESS: 'Banana' is preserved!")
        else:
            print("\nFAIL: 'Banana' was lost!")

        if 'Finance' in df_retrieved['Brand'].values:
            print("\nSUCCESS: 'Finance' is preserved!")
        else:
             print("\nFAIL: 'Finance' was lost!")

        # Check NaN
        if pd.isna(df_retrieved.loc[2, 'Price']):
             print("\nSUCCESS: NaN is NaN!")
        else:
             print("\nFAIL: NaN is not NaN!")

    except Exception as e:
        print(f"\nRetrieval Failed with Error: {e}")

if __name__ == "__main__":
    test_json_storage_logic()
