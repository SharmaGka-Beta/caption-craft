import sentencepiece as spm
import torch
import torch.nn as nn
import math
import io
import os
from constants import PAD_ID, UNK_ID, BOS_ID, EOS_ID, vocab

def make_tokenizer(dataset, vocab = vocab):

    tokenizer_dir = "./tokenizers"
    tokenizer_path = f"{tokenizer_dir}/vocab{vocab}k.model"

    os.makedirs(tokenizer_dir, exist_ok=True)
    if(not os.path.exists(tokenizer_path)):
        buffer = io.BytesIO()
        spm.SentencePieceTrainer.train(
            sentence_iterator=(row['caption'] for row in dataset), model_writer=buffer,
            model_type='bpe', vocab_size=vocab, character_coverage=1.0,
            pad_id=PAD_ID, unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID,
            shuffle_input_sentence=False, num_threads=1, minloglevel=2,
        )

        with open(tokenizer_path, "wb") as f:
            f.write(buffer.getvalue())

    return spm.SentencePieceProcessor(model_file= tokenizer_path)


def build_embeddings(P, device, vocab_size = vocab, d_model=256):

    P["token_embedding"] = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID).to(device)

def make_position_table(max_positions, embedding_size):

    table = torch.zeros(max_positions, embedding_size)

    positions = torch.arange(0, max_positions).unsqueeze(1).float()
    even_columns = torch.arange(0, embedding_size, 2).float()
    frequencies = torch.exp(even_columns * (-math.log(10000.0) / embedding_size))

    table[:, 0::2] = torch.sin(positions * frequencies)
    table[:, 1::2] = torch.cos(positions * frequencies)

    return table.unsqueeze(0)

def get_embedding(x, P, positional_encodings):

    x = P["token_embedding"](x)
    seq_len = x.size(1)

    x = x + positional_encodings[:, :seq_len, :]

    return x