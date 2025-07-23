import os
model = pickle.load(open(os.getenv("MODEL_PATH"), "rb"))
