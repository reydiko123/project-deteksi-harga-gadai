# app/models/price_loader.py
import pandas as pd

class PriceLoader:
    def __init__(self):
        self.df = pd.read_csv("app/data/price_data.csv")

    def get_price(self, kendaraan):
        row = self.df[self.df["kendaraan"] == kendaraan]
        return None if len(row) == 0 else int(row["harga"].values[0])

price_db = PriceLoader()