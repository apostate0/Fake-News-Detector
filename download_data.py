import urllib.request
import os

url = "https://zenodo.org/record/4561253/files/WELFake_Dataset.csv?download=1"
output_file = "WELFake_Dataset.csv"

if not os.path.exists(output_file):
    print(f"Downloading {output_file} from Zenodo...")
    try:
        urllib.request.urlretrieve(url, output_file)
        print("Download complete.")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
else:
    print(f"{output_file} already exists.")
