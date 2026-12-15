
import torch
from torch.utils.data import DataLoader
from functools import partial

from dataset import load_set
from embeddings import (
    make_tokenizer,
    make_position_table,
    build_embeddings,
    get_embedding
)
from preprocessing import (
    make_image_transformer,
    collate,
    max_positions
)
from resnet import build_resnet, visual_forward
from transformer import (
    build_decoder_layer,
    output_projections,
    causal_mask,
    decoder_forward,
    project_output
)
from datasets import concatenate_datasets
from constants import PAD_ID


CHECKPOINT_PATH = "./checkpoints/best_model.pt"
BATCH_SIZE = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_best_checkpoint(P, device):
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=True
    )

    for name, module in P.items():
        module.load_state_dict(checkpoint["model_state_dict"][name])

    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"Best validation loss: {checkpoint['best_val_loss']:.4f}")

    return checkpoint


def evaluate(loader, P, blocks, positional_encoding_table, device):
    for module in P.values():
        module.eval()

    criterion = torch.nn.CrossEntropyLoss(
        ignore_index=PAD_ID,
        reduction="sum"
    )

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0

    with torch.inference_mode():
        for images, captions in loader:
            images = images.to(device)
            captions = captions.to(device)

            decoder_input = captions[:, :-1]
            targets = captions[:, 1:]

            visual_features = visual_forward(P, blocks, images)

            x = get_embedding(
                decoder_input,
                P,
                positional_encoding_table
            )

            mask = causal_mask(decoder_input.size(1), device)

            x = decoder_forward(
                x, P, visual_features,
                num_layers=2,
                mask=mask
            )

            logits = project_output(x, P)

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )

            predictions = logits.argmax(dim=-1)
            valid_tokens = targets != PAD_ID

            total_correct += (
                (predictions == targets) & valid_tokens
            ).sum().item()

            total_tokens += valid_tokens.sum().item()
            total_loss += loss.item()

    average_loss = total_loss / total_tokens
    accuracy = 100 * total_correct / total_tokens

    print("\nTest Results")
    print("--------------------")
    print(f"Test Loss: {average_loss:.4f}")
    print(f"Token Accuracy: {accuracy:.2f}%")
    print(f"Correct Tokens: {total_correct}/{total_tokens}")

    return average_loss, accuracy


def main():
    print("Loading datasets...")

    train_dataset = load_set("train")
    validation_dataset = load_set("validation")
    test_dataset = load_set("test")

    print("Loading checkpoint metadata...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    # Use the same tokenizer artifact used during training.
    # Adjust this path if your tokenizer is stored elsewhere.
    import sentencepiece as spm
    caption_tokenizer = spm.SentencePieceProcessor(
        model_file="./tokenizers/vocab10000k.model"
    )

    vocab_size = caption_tokenizer.get_piece_size()

    image_transformer = make_image_transformer(train_dataset)

    collate_fn = partial(
        collate,
        tokenizer=caption_tokenizer,
        image_transformer=image_transformer
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_fn
    )

    max_pos = checkpoint["max_positions"]

    positional_encoding_table = make_position_table(
        max_pos, 256
    ).to(DEVICE)

    P = {}

    blocks = build_resnet(P, DEVICE)
    build_embeddings(P, DEVICE, vocab_size)
    build_decoder_layer(P, "decoder1", DEVICE)
    build_decoder_layer(P, "decoder2", DEVICE)
    output_projections(P, DEVICE, vocab_size=vocab_size)

    load_best_checkpoint(P, DEVICE)

    print("\nEvaluating test dataset...")
    evaluate(
        test_loader,
        P,
        blocks,
        positional_encoding_table,
        DEVICE
    )


if __name__ == "__main__":
    main()
