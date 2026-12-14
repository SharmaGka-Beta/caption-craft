from dataset import load_set
from embeddings import make_tokenizer
from preprocessing import make_image_transformer, collate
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

caption_tokenizer = make_tokenizer(train_dataset)
image_transformer = make_image_transformer(train_dataset)
