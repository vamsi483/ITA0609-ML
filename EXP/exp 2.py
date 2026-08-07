import pandas as pd

data = pd.read_csv("candidate_data.csv")

concepts = data.iloc[:, :-1].values
target = data.iloc[:, -1].values

specific = concepts[0].copy()
general = [["?" for _ in range(len(specific))]]

for i, h in enumerate(concepts):
    if target[i] == "Yes":
        for x in range(len(specific)):
            if h[x] != specific[x]:
                specific[x] = "?"
    else:
        pass

print("Most Specific Hypothesis:")
print(specific)

print("\nGeneral Hypothesis:")
print(general)
