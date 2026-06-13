import pandas as pd

url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"

house_data = pd.read_csv(url)

house_data.to_csv("Housing.csv", index=False)

print("Housing.csv downloaded successfully!")