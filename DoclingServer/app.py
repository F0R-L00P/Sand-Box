import json
from pathlib import Path

print("DoclingServer is running...")

# Document location inside Docker
file_path = Path("/app/data/processed/RelayComponents.json")

# Load the JSON document
with open(file_path, "r", encoding="utf-8") as file:
    document = json.load(file)

# Inspect the document structure
print("Document structure:\n")

for key, value in document.items():
    print(f"{key}: {type(value).__name__}")

print("\nDocument Statistics")
print("-------------------")

print("Document name:", document["name"])
print("Pages:", len(document["pages"]))
print("Groups:", len(document["groups"]))
print("Text elements:", len(document["texts"]))
print("Pictures:", len(document["pictures"]))
print("Tables:", len(document["tables"]))

# Examine the root of the document hierarchy
print("\nDocument Body:")
print(json.dumps(document["body"], indent=4)[:1000])

# Examine the first text element
print("\nFirst Text Element:")
print(json.dumps(document["texts"][0], indent=4))