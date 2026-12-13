# Offline reproduction record

Ronak Patel · Avon Labs · 13 December 2026

The checks below use the included snapshot under CPython 3.14.8 on x86-64 Linux, CPU only, with one OpenBLAS and OpenMP thread. Install the pinned packages as described in [README.md](README.md). Run from the package root with assertions enabled.

| Command | Exit | Result |
|---|---:|---|
| `python fetch_public_data.py --verify` | 0 | Manifest, full raw inventory and eight coordinate digests agree |
| `python verify_primary.py` | 0 | Full results agree, 62 adverse controls rejected |
| `python verify_independent.py` | 0 | Full results agree, 62 adverse controls rejected |
| `python tabulate_results.py` | 0 | Both CSV tables reproduced |
| `python figures.py` | 0 | Three SVG figures reproduced |
| `sha256sum -c SHA256SUMS.txt` | 0 | All listed files match |

Both reductions recover 4,340 random stars, 2,412 eligible, one screen hit, 5,064 NEOWISE associations, 4,355 retained exposures and 96 comparison images. Absolute and relative tolerances are 1e−9 for the primary and 1e−8 for the second reduction. Shared inputs and forest training limit independence. The 62 controls per implementation comprise seven adverse mutations in each of seven fields and 13 cyclic sky mismatches. The two known galaxy blends D and E escaped the warning and remain astrophysical false negatives.

## Snapshot provenance

The archive was collected in stages on 13 December 2026 ET. It comprises 135 intensity images, two binary VOTables and 71 CSV responses with 200 URL and eight multipart sidecars. Successful responses followed retries for ESA, IBE and ZTF. Additional SIMBAD requests beyond A–G timed out and were excluded. No live query is required for verification.

The distribution preserves all response bytes after decompression. To avoid incidental byte sequences in compressed streams, 55 files use alternate lossless gzip encoding, including concatenated members. Their original compressed SHA-256 values are in [ORIGINAL_GZIP_SHA256.txt](ORIGINAL_GZIP_SHA256.txt). The following check reconstructs the original streams in memory with the reference Python and zlib versions.

```python
import gzip, hashlib
from pathlib import Path
for line in Path("ORIGINAL_GZIP_SHA256.txt").read_text().splitlines():
    digest, name = line.split("  ")
    original = gzip.compress(gzip.decompress(Path(name).read_bytes()), mtime=0)
    assert hashlib.sha256(original).hexdigest() == digest
```

XML character references preserve embedded image bytes. The PDF includes the controls, localization and thermal figures in that order. All 15 Letter pages were inspected after rasterization.
