import torch.nn as nn
import torch
from constants import PAD_ID
from resnet import visual_forward
from embeddings import get_embedding
from transformer import causal_mask, decoder_forward, project_output

def run_epoch(dataloader, P, blocks, optimizer, encoding_table, device, training = True):

    for module in P.values():
        if training:
            module.train()
        else:
            module.eval()

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    total_loss = 0.0

    with torch.set_grad_enabled(training):
        for images, captions in dataloader:

            images = images.to(device)
            captions = captions.to(device)

            decoder_input = captions[:, :-1]
            targets = captions[:, 1:]

            visual_features = visual_forward(P, blocks, images)

            x = get_embedding(decoder_input, P, encoding_table)
            mask = causal_mask(decoder_input.size(1), device)

            x = decoder_forward(x, P, visual_features, mask = mask, num_layers=2)

            logits = project_output(x, P)

            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(dataloader)

    return average_loss

