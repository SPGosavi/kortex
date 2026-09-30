
import pandas as pd
import numpy as np

# Simulate the problem: Data loaded from text field often comes as all strings
data_dict = {
    'Price': ['1200', '900', '800', '600'],
    'RAM': ['8', '16', '16', '8'],
    'Rating': ['4.5', '4.3', '4.1', '3.9'],
    'Category': ['Premium', 'High', 'Medium', 'Medium']
}

# 1. Create DataFrame (defaults to object/string because input is strings)
df = pd.DataFrame.from_dict(data_dict)
print("Initial Types:")
print(df.dtypes)

# 2. Simulate the OLD logic (failed)
df_old = df.copy()
df_old = df_old.apply(pd.to_numeric, errors='ignore')
print("\nOld Logic Types (Expect Objects/Strings):")
print(df_old.dtypes)

# 3. Simulate the NEW logic (Aggressive)
print("\nApplying New Logic...")
for col in df.columns:
    forced_numeric = pd.to_numeric(df[col], errors='coerce')
    if forced_numeric.notna().sum() > 0:
        df[col] = forced_numeric

print("\nNew Logic Types (Expect int/float):")
print(df.dtypes)

# Verify
if df['Price'].dtype in [np.int64, np.float64] and df['Category'].dtype == 'object':
    print("\nSUCCESS: Numeric columns converted, Categorical preserved.")
else:
    print("\nFAILURE: Types not converted correctly.")
