import json

notebook_path = "notebooks/02_model_training.ipynb"

with open(notebook_path, "r", encoding="utf-8") as f:
    notebook = json.load(f)

keywords = [
    "random_split",
    "train_test_split",
    "Subset",
    "validation",
    "val_dataset",
    "val_indices"
]

print("\nSEARCHING NOTEBOOK FOR DATA SPLITTING CODE\n")

for i, cell in enumerate(notebook["cells"]):

    if cell["cell_type"] != "code":
        continue

    source = "".join(cell["source"])

    if any(word in source.lower() for word in keywords):
        print("=" * 65)
        print(f"CELL NUMBER: {i}")
        print("=" * 65)
        print(source)
        print()