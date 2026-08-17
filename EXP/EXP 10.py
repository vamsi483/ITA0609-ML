import numpy as np
from sklearn.mixture import GaussianMixture

data = np.array([
    [35], [40], [42], [45], [48],
    [70], [72], [75], [78], [82],
    [85], [88], [90], [92], [95]
])

model = GaussianMixture(n_components=2, random_state=42)
model.fit(data)

labels = model.predict(data)

print("Student Marks and Cluster:")
for mark, label in zip(data.flatten(), labels):
    print(mark, "-> Cluster", label)

print("\nCluster Means:")
print(model.means_.flatten())
