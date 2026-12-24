from huggingface_hub import HfApi
a = HfApi()
for m in a.list_models(author="mlx-community", search="GLM-4.6V"):
    if "Flash" in m.id:
        continue
    fs = a.list_repo_files(m.id)
    print(m.id, len(fs), "files,", sum(f.endswith(".safetensors") for f in fs), "shards")
