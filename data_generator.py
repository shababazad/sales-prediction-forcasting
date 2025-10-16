import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import argparse

def generate_sales(days=365, start_date='2023-01-01', seed=42):
    np.random.seed(seed)
    start = datetime.strptime(start_date, '%Y-%m-%d')
    
    dates = [start + timedelta(days=i) for i in range(days)]
    
    
    base_sales = 200 + 50 * np.sin(np.linspace(0, 3*np.pi, days))
    noise = np.random.normal(0, 20, size=days)
    trend = np.linspace(0, 100, days)
    sales = base_sales + noise + trend
    sales = np.maximum(sales, 0)

    df = pd.DataFrame({
        'date': dates,
        'sales': sales.round(2)
    })
    
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a sales dataset.")
    parser.add_argument("--days", type=int, default=365, help="Number of days of data to generate")
    parser.add_argument("--start_date", type=str, default="2023-01-01", help="Start date for dataset")
    parser.add_argument("--file_name", type=str, default="sales.csv", help="Output file name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (change to get different patterns)")
    
    args = parser.parse_args()

    df = generate_sales(days=args.days, start_date=args.start_date, seed=args.seed)
    df.to_csv(args.file_name, index=False)
    print(f"✅ {args.file_name} generated with {args.days} days of data starting from {args.start_date}")
