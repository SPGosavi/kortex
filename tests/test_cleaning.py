import pandas as pd
import numpy as np

def test_cleaning_improved():
    data = {
        'Price_Mixed': ['$1,200', '1500.50', '€200', '1000'], # 2 simple valid, 2 dirty
        'RAM_Mixed': ['16GB', '8', '32GB', '4'], # 2 simple valid, 2 dirty
        'Pure_Dirty': ['$100', '$200', '$300', '$400'], # 0 simple valid
        'Pure_Clean': ['1', '2', '3', '4'] # 4 simple valid
    }
    df = pd.DataFrame(data)
    
    print("Original Data Types:")
    print(df.dtypes)
    
    for col in df.columns:
        print(f"\nProcessing {col}...")
        # 1. Try simple conversion first
        simple_numeric = pd.to_numeric(df[col], errors='coerce')
        simple_valid_count = simple_numeric.notna().sum()
        print(f"  Simple valid count: {simple_valid_count}")
        
        # 2. Try cleaning strings (remove currency, commas, units)
        clean_numeric = None
        clean_valid_count = 0
        
        if df[col].dtype == 'object':
            try:
                # Keep only digits, dots, and minus sign.
                cleaned_col = df[col].astype(str).str.replace(r'[^\d.-]', '', regex=True)
                cleaned_col = cleaned_col.replace('', np.nan)
                clean_numeric = pd.to_numeric(cleaned_col, errors='coerce')
                clean_valid_count = clean_numeric.notna().sum()
                print(f"  Cleaned valid count: {clean_valid_count}")
                print(f"  Cleaned values: {clean_numeric.tolist()}")
            except Exception as e:
                print(f"  Cleaning exception: {e}")

        # 3. Choose the better one
        if clean_valid_count > simple_valid_count:
            df[col] = clean_numeric
            print(f"-> CHOSE CLEANED version")
        elif simple_valid_count > 0:
            df[col] = simple_numeric
            print(f"-> CHOSE SIMPLE version")
        else:
            print(f"-> NO CONVERSION possible")

    print("\nFinal Data:")
    print(df)

if __name__ == "__main__":
    test_cleaning_improved()
