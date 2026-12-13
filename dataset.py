from datasets import load_dataset, load_from_disk
from huggingface_hub import HfApi, hf_hub_download
import os

def load_set(split, fraction = 0.25):

    dir = f"./data/{split}_{int(fraction*100)}%"

    if(not os.path.exists(f"{dir}/dataset_info.json")):
        api = HfApi()
        all_files = api.list_repo_files("jxie/coco_captions", repo_type="dataset")

        split_files = sorted([f for f in all_files if f.startswith(f"data/{split}-")])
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
        dataset.save_to_disk(dir)

    return load_from_disk(dir)

train_dataset = load_set("train")
validation_dataset = load_set("validation")
test_dataset = load_set("test")


