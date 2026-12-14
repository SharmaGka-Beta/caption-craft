from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi, hf_hub_download
from torchvision import transforms
import os
import random
from constants import SEED

def load_set(split, fraction = 0.25):

    dataset_dir = "./data"
    dataset_path = f"{dataset_dir}/{split}_{int(fraction*100)}%"

    os.makedirs(dataset_dir, exist_ok=True)

    if(not os.path.exists(f"{dataset_path}/dataset_info.json")):
        api = HfApi()
        all_files = api.list_repo_files("jxie/coco_captions", repo_type="dataset")

        split_files = sorted([f for f in all_files if f.startswith(f"data/{split}-")])
        random.shuffle(split_files)
        num_shards = max(1, int(len(split_files) * fraction))
        selected_shards = split_files[:num_shards]

        local_parquets = [
            hf_hub_download(
                repo_id="jxie/coco_captions",
                filename=shard,
                repo_type="dataset"
            )
            for shard in selected_shards
        ]

        dataset = load_dataset("parquet", data_files=local_parquets, split="train")
        dataset.save_to_disk(dataset_path)

    return load_from_disk(dataset_path)


IMAGE_TRANSFORM = transforms.Compose([transforms.Resize((224, 224)), 
                                         transforms.ToTensor(), 
                                         transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

def image_to_tensor(image):
    return IMAGE_TRANSFORM(image)

def make_list(dataset):

    images = []
    captions = []

    sz = len(dataset)

    for i in range(0, sz, 5):

        images.append(image_to_tensor(dataset[i]['image']))

        captions.append([])

        for j in range(5):
            captions.append()


