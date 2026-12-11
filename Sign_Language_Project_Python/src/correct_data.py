#if we want to record samples for A again after collecting all data then run this code without # below in the code. moreover if we want to collect samples for anyother particular letter, then replace A with that Letter

import numpy as np
from config import DATA_FILE

data = np.load(DATA_FILE)

X = data["X"]
y = data["y"]

print("A samples before:", np.sum(y == "A"))

#correctIndices = np.where(y != "A")[0]

#X = X[correctIndices]
#y = y[correctIndices]

np.savez_compressed(DATA_FILE, X=X, y=y)

print("A samples remaining:", np.sum(y == "A"))
print("Dataset updated")