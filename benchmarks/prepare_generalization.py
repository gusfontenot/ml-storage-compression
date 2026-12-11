"""Prepare Silesia and Enron test streams with exact-overlap checks."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryFile
from zipfile import ZipFile

from benchmarks.prepare_napierone import sha256, write_json
from benchmarks.run_napierone import CHUNK_BYTES

SOURCES = {
    "silesia": "https://sun.aei.polsl.pl/~sdeor/corpus/silesia.zip",
    "enron": "https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz",
}
ARCHIVE_SHA256 = {
    "silesia": "0626e25f45c0ffb5dc801f13b7c82a3b75743ba07e3a71835a41e3d9f63c77af",
    "enron": "b3da1b3fe0369ec3140bb4fbce94702c33b7da810ec15d718b3fadf5cd748ca7",
}


def chunk_hashes(path):
    with path.open("rb") as stream:
        return {hashlib.sha256(block).digest() for block in iter(lambda: stream.read(CHUNK_BYTES), b"")}


def scan_silesia(archive, blocked, packed):
    accepted = set()
    skipped = 0
    with ZipFile(archive) as bundle:
        for member in sorted(bundle.namelist()):
            with bundle.open(member) as stream:
                payload = stream.read()
            digest = hashlib.sha256(payload).hexdigest()
            nested = set()
            if member in ("mozilla", "samba"):
                with bundle.open(member) as stream, tarfile.open(fileobj=stream, mode="r|") as inner:
                    for entry in inner:
                        if entry.isfile():
                            with inner.extractfile(entry) as file:
                                nested.add(hashlib.file_digest(file, "sha256").hexdigest())
            hashes = {digest, *nested}
            if hashes & blocked:
                skipped += 1
                continue
            packed.write(payload)
            accepted.update(hashes)
    return len(bundle.namelist()) - skipped, skipped, sorted(accepted)


def scan_enron(archive, blocked, packed):
    count = skipped = 0
    with tarfile.open(archive, "r|gz") as bundle:
        for member in bundle:
            if not member.isfile() or not member.size or not member.name.startswith("maildir/"):
                continue
            with bundle.extractfile(member) as stream:
                payload = stream.read()
            if hashlib.sha256(payload).hexdigest() in blocked:
                skipped += 1
                continue
            count += 1
            packed.write(payload)
    return count, skipped, []


def prepare(name, archive, napier_data, output, silesia=None):
    manifest = napier_data / "manifest.json"
    records = json.loads(manifest.read_text())["splits"]
    # Exclude all NapierOne roles, including its original training files.
    blocked_members = {
        member["sha256"] for record in records.values() for member in record["members"]
    }
    blocked_chunks = set()
    for record in records.values():
        source = napier_data / record["file"]
        if sha256(source) != record["sha256"]:
            raise ValueError(f"NapierOne split hash mismatch: {source}")
        blocked_chunks.update(chunk_hashes(source))

    archive_sha = sha256(archive)
    if archive_sha != ARCHIVE_SHA256[name]:
        raise ValueError(f"{name} archive SHA-256 mismatch")
    silesia_manifest_sha = None
    if name == "enron":
        other = silesia / "manifest.json"
        silesia_manifest_sha = sha256(other)
        details = json.loads(other.read_text())
        source = silesia / "workload.bin"
        if (details["name"] != "silesia" or details["napier_manifest_sha256"] != sha256(manifest)
                or sha256(source) != details["sha256"]):
            raise ValueError("Silesia manifest does not match this experiment")
        blocked_members.update(details["silesia_member_hashes"])
        blocked_chunks.update(chunk_hashes(source))

    output.mkdir(parents=True, exist_ok=False)
    destination = output / "workload.bin"
    skipped_chunks = 0
    scan = scan_silesia if name == "silesia" else scan_enron
    with TemporaryFile(dir=output) as packed:
        members, skipped_members, member_hashes = scan(archive, blocked_members, packed)
        packed.seek(0)
        with destination.open("xb") as stream:
            while block := packed.read(CHUNK_BYTES):
                if hashlib.sha256(block).digest() in blocked_chunks:
                    skipped_chunks += 1
                    continue
                stream.write(block)
    size = destination.stat().st_size
    if not size:
        raise ValueError(f"No independent data found in {archive}")
    write_json(output / "manifest.json", {
        "name": name, "source": SOURCES[name], "archive_sha256": archive_sha,
        "napier_manifest_sha256": sha256(manifest), "silesia_manifest_sha256": silesia_manifest_sha,
        "members": members, "overlapping_members_skipped": skipped_members,
        "overlapping_chunks_skipped": skipped_chunks, "silesia_member_hashes": member_hashes,
        "chunk_bytes": CHUNK_BYTES, "bytes": size, "sha256": sha256(destination),
    })
    print(f"{name}: {members:,} source files, {size:,} bytes, "
          f"{skipped_members:,} overlapping files and {skipped_chunks:,} overlapping chunks removed",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=SOURCES)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--napier-data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--silesia", type=Path)
    args = parser.parse_args()
    if args.corpus == "enron" and args.silesia is None:
        parser.error("Enron requires the prepared --silesia corpus for the overlap check")
    prepare(args.corpus, args.archive, args.napier_data, args.output, args.silesia)
