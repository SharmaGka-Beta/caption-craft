from dataset import load_set
from datasets import concatenate_datasets
from embeddings import make_tokenizer, make_position_table, build_embeddings
from preprocessing import make_image_transformer, collate, max_positions
from transformer import build_decoder_layer, output_projections
from resnet import build_resnet
from train import run_epoch
from constants import epochs, learning_rate, batch_size, patience
from functools import partial
from torch.utils.data import DataLoader
import torch
import random
import os
import time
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

max_pos = max_positions(concatenate_datasets([train_dataset,validation_dataset,test_dataset]), caption_tokenizer)

collate_fn = partial(collate, tokenizer = caption_tokenizer, image_transformer = image_transformer)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle = True, num_workers=2, pin_memory=True, collate_fn=collate_fn)
validation_loader = DataLoader(validation_dataset, batch_size=batch_size, shuffle = False, num_workers=2, pin_memory=True, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle = False, num_workers=2, pin_memory=True, collate_fn=collate_fn)

P = {}

blocks = build_resnet(P, device)

positional_encoding_table = make_position_table(max_pos, 256).to(device)

build_embeddings(P, device, caption_tokenizer.get_piece_size())

build_decoder_layer(P, "decoder1", device)
build_decoder_layer(P, "decoder2", device)

output_projections(P, device, vocab_size=caption_tokenizer.get_piece_size())

optimizer = torch.optim.AdamW([p for module in P.values() for p in module.parameters()], lr=learning_rate)


best_val_loss = float("inf")
checkpoint_path = "./checkpoints/best_model.pt"

os.makedirs("./checkpoints", exist_ok=True)

def fmt_time(seconds):
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m}m {s}s"

training_start = time.perf_counter()
no_improvement = 0

for i in range(epochs):

    epoch_start = time.perf_counter()

    train_loss = run_epoch(train_loader, P, blocks, optimizer, positional_encoding_table, device)
    val_loss = run_epoch(validation_loader, P, blocks, optimizer, positional_encoding_table, device, training=False)

    epoch_time = time.perf_counter() - epoch_start
    total_time = time.perf_counter() - training_start

    print(f"Epoch {i+1}/{epochs} | "f"Train Loss: {train_loss:.4f} | "f"Val Loss: {val_loss:.4f} | Epoch Time: {fmt_time(epoch_time)} | Total Time: {fmt_time(total_time)}")

    if(val_loss < best_val_loss):

        best_val_loss = val_loss

        torch.save({
            "epoch": i + 1,
            "model_state_dict": {
                name: module.state_dict()
                for name, module in P.items()
            },
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "tokenizer_vocab_size": caption_tokenizer.get_piece_size(),
            "max_positions": max_pos
        }, checkpoint_path)

    else:
        no_improvement += 1

    if(no_improvement >= patience):
        print("Early Stopping")
        break
    