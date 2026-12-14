import sentencepiece as spm
import io
import os
from constants import PAD_ID, UNK_ID, BOS_ID, EOS_ID

def make_tokenizer(dataset, vocab = 10000):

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