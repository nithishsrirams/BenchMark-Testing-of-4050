import os
import urllib.request
import tarfile
from urllib.error import HTTPError, URLError

matrices = [
    ("HB", "ash85"),
    ("HB", "west0479"),
    ("HB", "arc130"),
    ("HB", "bcsstk14"),
    ("FEMLAB", "poisson3Da"),
    ("Cylshell", "s3rmt3m3"),
    ("Williams", "consph"),
    ("Rajat", "rajat31"),
    ("Williams", "cop20k_A"),
    ("Williams", "cant"),
]

base_url = "https://sparse.tamu.edu/MM"

os.makedirs("data/matrices", exist_ok=True)

for group, matrix in matrices:
    url = f"{base_url}/{group}/{matrix}.tar.gz"
    filename = f"data/matrices/{matrix}.tar.gz"

    print(f"Downloading {matrix} ({group})...")
    try:
        urllib.request.urlretrieve(url, filename)
    except (HTTPError, URLError) as exc:
        print(f"  Skipped {matrix}: {exc}")
        continue

    try:
        with tarfile.open(filename, "r:gz") as tar:
            tar.extractall("data/matrices", filter="data")
    except tarfile.TarError as exc:
        print(f"  Failed to extract {matrix}: {exc}")
        continue

print("Done!")