import torch
import os
from torch.nn.utils.rnn import pad_sequence
from torchvision import transforms

def make_image_transformer(dataset, fraction = 0.25):

    transform = transforms.Compose([
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    stats_dir = "./data/image_stats"
    stats_path = f"{stats_dir}/{int(fraction*100)}%.pt"

    os.makedirs(stats_dir, exist_ok=True)

    if(os.path.exists(stats_path)):

        stats = torch.load(stats_path, map_location="cpu")
        mean = stats["mean"]
        std = stats["std"]

        return transforms.Compose([transform,
                                    transforms.Normalize(mean=mean.tolist(), std=std.tolist())])

    channel_sum = torch.zeros(3)
    channel_squared_sum = torch.zeros(3)
    total_pixels = 0

    seen = set()

    for datapoint in dataset:

        if(datapoint['cocoid'] in seen):
            continue

        seen.add(datapoint['cocoid'])

        image = transform(datapoint["image"])
        channel_sum += image.sum(dim=(1, 2))
        channel_squared_sum += (image ** 2).sum(dim=(1, 2))

        total_pixels += image.shape[1] * image.shape[2]

    mean = channel_sum / total_pixels
    variance = channel_squared_sum / total_pixels - mean ** 2

    std = torch.sqrt(variance)

    torch.save({"mean": mean, "std": std}, stats_path)

    return transforms.Compose([transform,
                                transforms.Normalize(mean=mean.tolist(), std=std.tolist())])


def collate(batch, tokenizer, image_transformer):

    images = []
    captions = []

    for datapoint in batch:

        images.append(image_transformer(datapoint['image']))
        caption_tokens = tokenizer.encode(datapoint['caption'], out_type=int)

        caption_tokens = [tokenizer.bos_id()] + caption_tokens + [tokenizer.eos_id()]

        captions.append(torch.tensor(caption_tokens, dtype=torch.long))

    images = torch.stack(images)

    captions = pad_sequence(
        captions,
        batch_first=True,
        padding_value=tokenizer.pad_id()
    )

    return images, captions

def max_positions(dataset, tokenizer, fraction = 0.25):

    position_dir = "./data"
    position_path = f"{position_dir}/max{int(fraction*100)}%"

    os.makedirs(position_dir, exist_ok=True)

    if(not os.path.exists(position_path)):
        max_positions = max(len(tokenizer.encode(row["caption"], out_type=int)) + 2 for row in dataset)

        torch.save({"max_positions": max_positions}, position_path)

    loaded = torch.load(position_path, map_location="cpu")
    return loaded["max_positions"]
