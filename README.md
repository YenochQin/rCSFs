# rCSFs

[中文说明](README.zh-CN.md)

High-performance Rust-powered tools for working with atomic-physics CSF (Configuration State Function) data in Python.

rCSFs focuses on two jobs:

1. Convert large CSF text files into Parquet for downstream analysis.
2. Generate fixed-width descriptor tables for machine learning workflows.

The current Python API is function-based and centered around streaming, parallel processing, and Parquet-first data pipelines.

## Descriptor CSF datasets

This checkout generates and processes CSFs as V3 descriptor Parquet with a
companion TOML header. The compact Int8 columns preserve occupations, physical
seniority, subshell 2J+1, cumulative 2K+1, total 2J+1 and parity. The header records the
orbital tables, electron count, final Parquet SHA-256 and a row range for each
explicit (2J, parity) block. Parquet metadata binds the header body, including
the ordered block index. See the [on-disk format](docs/CSF_DESCRIPTOR_GUIDE.md#disk-layout).

The Python wheel includes the `rcsfs` package and native CLI. See
[development](docs/development.md) for building from this checkout and
[release preparation](docs/releasing.md) for version and packaging details.

## Generate a dataset

Create an editable TOML template from the calculation directory.

```fish
rcsfs csfsgenerate init-config
```

For example, save this model in `rcsfs.toml`.

```toml
conf = "helium"

[csfsgenerate]
inactive_core = 0
reference_configuration = ["1s(2,*)"]
active_space = "2s"
j_min = 0
j_max = 0
excitations = 2
```

```fish
rcsfs -c rcsfs.toml
rcsfs info helium_desc.parquet --json
```

This writes `helium_desc.parquet` and `helium_header.toml`. Use
`output` in TOML or `--output` on the CLI to choose the descriptor filename.
An `as` level with `conf` names the pair `{conf}_as{level}raw_desc.parquet`
and `{conf}_as{level}raw_header.toml`. Use `--transcript` to read a generation
transcript. Disk generation is the default. Use `--estimate-only` to see the
planned record count and space requirement.

## Import, transform and restore

```fish
rcsfs convert reference.c reference_desc.parquet
rcsfs zero-first reference_desc.parquet helium_desc.parquet ordered_desc.parquet --json
rcsfs interacting reference_desc.parquet helium_desc.parquet -o filtered_desc.parquet --json
rcsfs jsplit ordered_desc.parquet --prefix block
rcsfs restore-csfs --descriptors ordered_desc.parquet --header ordered_header.toml --output ordered.c
```

`convert` imports GRASP text directly. Keep each descriptor file with its
companion header. Both `name_desc.parquet` and the earlier
`name_descriptors.parquet` resolve to `name_header.toml`. Text recovery uses an
explicit restore command. For layer-by-layer calculations, run `csfs-split` once with the desired
active spaces in increasing order. Within each explicit symmetry block, every
layer starts with all rows of the previous layer in the same order. New rows
follow in source order.

```fish
rcsfs csfs-split pool_desc.parquet --header pool_header.toml --prefix lbl \
    --space AS1=2s,2p --space AS2=3s,3p,3d --space AS3=4s,4p,4d
```

Each target gets its own descriptor and header. Include the largest space as a
separate target to give it the same ordering. This example also writes
`lblAS3_desc.lbl-prefix.json` with the file bindings and per-block prefix counts.
See the [manifest format](docs/CSF_DESCRIPTOR_GUIDE.md#layer-by-layer-split-order).

`zero-first` and `interacting` read and write V3 descriptor/header pairs directly.
`zero-first` writes the reference rows first in each explicit symmetry block,
followed by the full-basis rows absent from that reference block.
The output header records the number of leading reference rows in
`[block_info].zero_order_counts`, one integer per block in file order.
`interacting` writes the reference rows followed by the non-reference
candidates that pass the occupation-based structural upper bound. This bound
may retain candidates that full angular selection would discard.

## Python

```python
from pathlib import Path

from rcsfs import (
    convert_csfs,
    descriptor_header_path,
    read_csfs,
    restore_csfs_from_descriptors,
    select_csfs,
)

basis = Path("basis_desc.parquet")
convert_csfs(Path("basis.c"), basis)
header, rows = read_csfs(basis, include_block_id=True)
selected = Path("selected_desc.parquet")
select_csfs(basis, selected, [0])
restore_csfs_from_descriptors(selected, descriptor_header_path(selected), Path("selected.c"))
```

`read_csfs` returns header data and numerical rows with zero-based indices.
Selection and partial restoration accept unique increasing source indices.
Other operations include `merge_csfs`, `match_csfs`, `partition_csfs`,
`split_csfs_by_active_spaces`, `split_csfs_by_j`, and
`select_interacting_csfs`. For native generation, call
`generate_csfs_from_transcript(transcript, output_path)`.

## Development

See [the V3 descriptor guide](docs/CSF_DESCRIPTOR_GUIDE.md)
for the physical channels and [the changelog](docs/CHANGELOG.md) for changes
since 3.0.1. rCSFs is distributed under the [MIT license](LICENSE).

[CSF generation source layout](docs/GENERATION_SOURCE_LAYOUT.md)
