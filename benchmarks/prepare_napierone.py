"""Prepare deterministic, disjoint byte streams from public NapierOne files."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile, TemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

BASE = "https://s3.eu-north-1.amazonaws.com/napierone.com/NapierOne/Data/"
SOURCE = "https://registry.opendata.aws/napierone/"
SEED = 42
SPLITS = ("train", "validation", "test")
# SHA-256 values published in the adjacent *_zip_hashes.txt files.
PILOT = {
    "TXT/TXT-tiny": "e93415331e596a880012ddc22e475ef0e5f5d599ba1a8cede98310da2defcf82",
    "CSV/CSV-tiny": "d356a056740c9ba9ba3453159e626daacdd8934c68365f439ff6f8f1463f2167",
    "PDF/PDF-tiny": "c30b0a70b420c2e1b81ae600edb5eda3638ac2cab302331f5135d07cd189a276",
    "DOCX/DOCX-tiny": "9ef39c3b19e003b6ddb0f430bfbfc14e801e01be7f0215274355f7352dfbfdd2",
    "BMP/BMP-FROM-WEB-tiny": "0d4142022484be02636be9f389ce520caf0d3bb236d1d1333e8cd540acfd253f",
    "JPG/JPG-from-web-tiny": "6a4644b5a8bed0f56d750e9329aa0d9b588705dd9985affe256e1a3ccb71bc3d",
    "PNG/PNG-FROM-WEB-tiny": "60cae78b72d233f1335b0247ca0dc71531f20b0a0e2c25953c369cd218ddced2",
    "MP4/MP4-FROM-WEB-tiny": "86e653f16b84a43710b784c9036c9d9d32d7d76ab238be87eebf0e9542b88d3b",
}
SCALE = {
    "TXT/TXT-small": "798661c40fb5dd411e3fb5b2d84245057e8a9eb91580b06ea56947be11776a8f",
    "CSV/CSV-small": "9213cc9845e024c9f10f90a4cd44d762bcc180df53a98483e69437b33def3dd3",
    "PDF/PDF-small": "c327de0cb1582986cddc887c779fc452887479d022e64c5574c136ee8ceee463",
    "DOCX/DOCX-small": "80214dd59918f610c6c358af953bc3d87595fe8548e49e14f4e55fb140f5e637",
    "BMP/BMP-FROM-WEB-small": "e6c2b138a7ffcd7936313deab3691485b86b0d3c99d6f9a28b69c25c1d117063",
    "JPG/JPG-from-web-small": "bb36f4a77a2a78862988cb3f59250dd076a876be8caca54ddad4f815ffa2a6ea",
    "PNG/PNG-FROM-WEB-small": "9d766ebff0a98da78c7eae85207dd58b0bb52cc92fdf626c080fe08014c240ec",
    "MP4/MP4-FROM-WEB-small": "f6ddfcb09dcb1c2d1d381c6b9d51106eafbacfbf2dfc5e878f944eaf582552d6",
    "ZIP/ZIP-DEFLATE-tiny": "7702aa20914462aa39798c5c4659a2fa53e9ea90cf2cd9274cd433d03dbde8a2",
}
PROFILES = {"pilot": PILOT, "scale": SCALE}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def cache_archive(cache, entry):
    key, expected = entry
    path = cache / f"{Path(key).name}.zip"
    if path.exists():
        if sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch in cached archive {path}")
        return path

    with NamedTemporaryFile(dir=cache, prefix=path.name + "-", delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        print(f"Downloading {key}.zip", flush=True)
        with urlopen(f"{BASE}{key}.zip", timeout=90) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=2**20)
        if sha256(partial) != expected:
            raise ValueError(f"SHA-256 mismatch after downloading {key}.zip")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def split_for(digest):
    # Stable across profiles and formats so identical payloads cannot cross splits.
    bucket = int(hashlib.sha256(f"{SEED}:{digest}".encode()).hexdigest(), 16) % 100
    return "train" if bucket < 50 else "validation" if bucket < 65 else "test"


def prepare(profile, cache, output):
    if output.exists():
        raise FileExistsError(output)
    archives = PROFILES[profile]
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(archives)) as pool:
        paths = list(pool.map(lambda entry: cache_archive(cache, entry), archives.items()))

    output.mkdir(parents=True, exist_ok=False)
    splits = {
        name: {"file": f"{name}.bin", "bytes": 0, "members": [], "bytes_by_format": {}}
        for name in SPLITS
    }
    seen = set()
    with ExitStack() as stack:
        members = []
        for key, path in zip(archives, paths, strict=True):
            archive = stack.enter_context(ZipFile(path))
            kind = key.split("/")[0].lower()
            for info in archive.infolist():
                if info.file_size and Path(info.filename).suffix.lower() == f".{kind}":
                    order = hashlib.sha256(f"{SEED}:{key}:{info.filename}".encode()).hexdigest()
                    members.append((order, key, kind, archive, info))
        streams = {
            name: stack.enter_context((output / record["file"]).open("xb"))
            for name, record in splits.items()
        }
        for _, key, kind, archive, info in sorted(members, key=lambda member: member[0]):
            # Treat each member as opaque bytes. Never extract to its archive path.
            with archive.open(info) as src, TemporaryFile(dir=output) as payload:
                digest = hashlib.sha256()
                while block := src.read(2**20):
                    digest.update(block)
                    payload.write(block)
                checksum = digest.hexdigest()
                if checksum in seen:
                    continue
                seen.add(checksum)
                split = split_for(checksum)
                record = splits[split]
                record["members"].append({
                    "archive": f"{key}.zip", "member": info.filename,
                    "offset": record["bytes"], "bytes": info.file_size, "sha256": checksum,
                })
                record["bytes"] += info.file_size
                record["bytes_by_format"][kind] = record["bytes_by_format"].get(kind, 0) + info.file_size
                payload.seek(0)
                shutil.copyfileobj(payload, streams[split], length=2**20)

    for name, record in splits.items():
        if not record["bytes"]:
            raise ValueError(f"Empty {name} split")
        record["sha256"] = sha256(output / record["file"])
        print(f"{name}: {len(record['members'])} files, {record['bytes']:,} bytes", flush=True)
    write_json(output / "manifest.json", {
        "source": SOURCE, "profile": profile, "seed": SEED,
        "archive_sha256": {f"{key}.zip": digest for key, digest in archives.items()},
        "splits": splits,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/napierone_downloads"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.profile, args.cache, args.output)
