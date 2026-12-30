"""Download the pinned IBM Telco sample and verify its exact bytes."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

URL = ("https://raw.githubusercontent.com/IBM-Labs/"
       "telco-customer-churn-on-icp4d/"
       "d5371f5d83a446ad5673cbcca3b814b926491f8a/"
       "data/Telco-Customer-Churn.csv")
EXPECTED = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
DEST = Path(__file__).resolve().parent / "data" / "Telco-Customer-Churn.csv"

def main():
    if DEST.exists():
        raw = DEST.read_bytes()
    else:
        with urlopen(URL, timeout=40) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Dataset checksum mismatch. Use the pinned source in data/SOURCE.md.")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not DEST.exists():
        temporary = DEST.with_suffix(".download")
        temporary.write_bytes(raw)
        temporary.replace(DEST)
    print(f"Verified dataset: {DEST.name} ({len(raw):,} bytes)")

if __name__ == "__main__":
    main()
