from dataset import load_set
import torch
import random
from constants import SEED

random.seed(SEED)

train_dataset = load_set("train")
validation_dataset = load_set("validation")
test_dataset = load_set("test")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(train_dataset)
print(train_dataset.features)
print(train_dataset[0])