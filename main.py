from dataset import load_set
from embeddings import make_tokenizer, make_position_table, build_embeddings
from preprocessing import make_image_transformer, collate
from transformer import build_decoder_layer, causal_mask, build_feed_forward, output_projections
from resnet import build_resnet
from functools import partial
from torch.utils.data import DataLoader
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

max_positions = max(len(caption_tokenizer.encode(row["caption"], out_type=int)) + 2 for row in train_dataset)

collate_fn = partial(collate, tokenizer = caption_tokenizer, image_transformer = image_transformer)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle = True, num_workers=2, pin_memory=True, collate_fn=collate_fn)
validation_loader = DataLoader(validation_dataset, batch_size=4, shuffle = False, num_workers=2, pin_memory=True, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=4, shuffle = False, num_workers=2, pin_memory=True, collate_fn=collate_fn)

P = {}

blocks = build_resnet(P, device)

positional_encoding_table = make_position_table(max_positions, 256).to(device)

build_embeddings(P, device, caption_tokenizer.get_piece_size())

build_decoder_layer(P, "decoder1", device)
build_decoder_layer(P, "decoder2", device)

build_feed_forward(P, d_model=256, d_ff=1024, device=device)

output_projections(P, device)



