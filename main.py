from dataset import load_set
from datasets import concatenate_datasets
from embeddings import make_tokenizer, make_position_table, build_embeddings
from preprocessing import make_image_transformer, collate, max_positions
from transformer import build_decoder_layer, causal_mask, output_projections, decoder_forward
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

max_positions = max_positions(concatenate_datasets([train_dataset,validation_dataset,test_dataset]), caption_tokenizer)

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

output_projections(P, device)


batch_size = 2
caption_length = 10
image_length = 196
d_model = 256

x = torch.randn(batch_size, caption_length, d_model, device=device)
visual_features = torch.randn(batch_size, image_length, d_model, device=device)

mask = causal_mask(caption_length, device)

output = decoder_forward(x, P, visual_features, num_layers=2, mask=mask)

print(output.shape)
