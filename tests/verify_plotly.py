import pandas as pd
import plotly.express as px
import plotly.utils
import json
import numpy as np

def test_plotly_generation():
    print("Testing Plotly JSON generation...")
    df = pd.DataFrame({
        'A': np.random.rand(10),
        'B': np.random.rand(10),
        'C': ['X', 'Y'] * 5
    })
    
    # 1. Heatmap
    corr = df[['A', 'B']].corr()
    fig_corr = px.imshow(corr)
    json_corr = json.dumps(fig_corr, cls=plotly.utils.PlotlyJSONEncoder)
    print("Correlation JSON generated successfully.")
    
    # 2. Histogram
    fig_hist = px.histogram(df, x='A')
    json_hist = json.dumps(fig_hist, cls=plotly.utils.PlotlyJSONEncoder)
    print("Histogram JSON generated successfully.")
    
    print("Plotly verification passed!")

if __name__ == "__main__":
    test_plotly_generation()
