from dataset import load_set, image_to_tensor
from embeddings import make_tokenizer
import torch
import random
from constants import SEED

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

train_dataset = load_set("train")
validation_dataset = load_set("validation")
test_dataset = load_set("test")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(train_dataset.features)

print(train_dataset[0])
