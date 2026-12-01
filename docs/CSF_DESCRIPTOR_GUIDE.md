# V3 CSF descriptor guide

Generate the descriptor and its companion TOML with `rcsfs csfsgenerate`, or
convert an existing GRASP text file with `rcsfs convert`. V3 requires an rCSFs
build with `DESCRIPTOR_VERSION == 3`. Regenerate unindexed V3, V1 and V2 data from the original
CSF text or generation inputs.

The [V3 generation plan](CSF_DESCRIPTOR_V3_PLAN.md) records the format design,
validation cases and integration with the other repositories.

```python
from rcsfs import DESCRIPTOR_VERSION, convert_csfs

assert DESCRIPTOR_VERSION == 3
stats = convert_csfs("calculation.c", "calculation_desc.parquet")
```

## Disk layout

Each row stores one ordered jj-CSF as `4M+2` non-null, unscaled Int8 values,
where `M` is the size of the ordered peel table. The four columns for each
zero-based orbital index `i` are followed by the two global columns.

| Column | Meaning |
| --- | --- |
| `sub{i}_occupation` | Subshell occupation, from zero to its capacity |
| `sub{i}_seniority` | Physical seniority, zero in empty and full subshells |
| `sub{i}_two_j_plus_one` | Subshell `2Jᵢ+1`, one in empty and full subshells |
| `sub{i}_cumulative_two_k_plus_one` | `2Kᵢ+1` after coupling through this orbital |
| `total_two_j_plus_one` | Total `2J+1` |
| `parity` | +1 for even, −1 for odd |

The chain begins at `K=0`. Empty and full subshells preserve the preceding K.
The final K equals total J. All angular codes are 1 through 127, corresponding
to physical `2J` or `2K` of 0 through 126. Configuration limits `j_min` and
`j_max` and CLI block summaries still use physical `2J`. A pure closed core with
an empty peel table has one row `[1, 1]`.

Parquet uses the signed 8-bit logical type over its INT32 physical type. The
exact ordered column names are recorded in `feature_columns` and `global_columns`.
Required metadata also includes `descriptor_version=3`,
`channels_per_subshell=4`, `descriptor_dtype=int8`, `seniority_encoding=physical`,
`max_two_j=126`, `normalized=false`, `subshell_count`, and `peel_subshells`.
The first TOML line has the exact ASCII form `descriptor_sha256 = "<64 lowercase hex digits>"`
followed by LF. It stores the SHA-256 of the entire, closed Parquet file, including
its footer. Parquet metadata `source_header_sha256` covers every TOML byte after
that first LF, including comments and trailing whitespace. Both digests are required.

The header contains the five original CSF header lines, the electron count including
the core, and an ordered `[[block_info.blocks]]` record for each explicit symmetry
block. The four integer fields are physical `two_j`, `parity` (+1 or −1),
zero-based logical `start_row`, and positive `length`. The block ranges are contiguous
and cover the entire Parquet. The lengths also appear in `block_info.block_lengths`.
An index entry can span Parquet row groups. Adjacent blocks with equal symmetry
keep separate entries. All operations that publish a new pair rebuild and bind its index.

The supported subshell state tables use occupation, physical seniority and J to
identify a state. This is the ordinary Suite domain with additional state label
`w=0`. Validation checks occupation capacity, allowed subshell states, parity,
electron count, every coupling triangle and the final total J.
In the supported catalog, the seniority-4 terms of a j=9/2 shell at subshell
J=4 and J=6 each have multiplicity two. V3 rejects both terms for four
electrons and four holes because the row has no additional term label.

## Text conversion and restoration

An explicit printed zero constrains the state or coupling. For a blank field,
conversion uses the allowed states, printed couplings and total J to recover a
unique complete chain. Ambiguous input reports the block, row and subshell.
Restoration writes the canonical state and coupling fields from the numeric row.
The same CSF and V3 row survive reimport, including when the source text printed
a normally omitted value. Legacy GRASP text tools with four-character angular
fields cannot read a five-character half-integer such as `105/2`. Keep that
case in the numeric dataset for consumers that support the full V3 range.

```python
from rcsfs import descriptor_header_path, restore_csfs_from_descriptors

basis = "calculation_desc.parquet"
restore_csfs_from_descriptors(basis, descriptor_header_path(basis), "selected.c", indices=[0])
```

## Layer-by-layer split order

The native `csfs-split` command accepts a full-interaction dataset and an
ordered list of nested active spaces. A retained orbital limit may stay the same
or increase, and a layer may introduce another orbital symmetry. For each
explicit source block, the command groups rows by the first layer that admits
all their occupied orbitals. A layer includes all groups up to its own, in
layer order. Each group preserves the original relative order. A missing block
contributes zero rows. Separate blocks with the same J and parity retain their
source identities. Supply the largest layer explicitly when it also needs this
ordering. Each output must contain at least one CSF.

The JSON manifest lives next to the largest output, with `.parquet` replaced
by `.lbl-prefix.json`. Its `format` is `rcsfs.lbl-prefix.v1`. The `source`
object and each layer's `binding` record SHA-256 digests of the entire descriptor
and the entire TOML file, including its first line. The `layers` array follows
the target declaration order. Each layer names its descriptor and header
relative to the manifest and lists one entry per explicit source block.

| Field | Meaning |
| --- | --- |
| `source_block`, `output_block` | Zero-based block numbers. A block absent from a layer has a null output number. |
| `rows`, `parent_rows` | Current block length and the corresponding block length in the preceding layer. The first layer has zero parent rows. |
| `rows_sha256`, `prefix_sha256` | Ordered row digests of the whole block and its leading `parent_rows`. An empty sequence uses SHA-256 of zero bytes. |

To reproduce a row digest, expand each V3 row into the manifest's `source_peel`
order. Insert each missing empty slot as `[0, 0, 1, preceding cumulative 2K+1]`,
starting with cumulative code 1. Hash the concatenated signed Int8 row bytes,
including both global columns, with no separators. The producer reopens each
staged descriptor/header pair and checks both digests before publishing the
batch. A consumer can locate the parent by `source_block`, verify both file
bindings and compare the child's prefix digest to the parent's whole-block digest.

Non-nested targets, duplicate CSFs within a source block and a zero-first source
are rejected. Prefix counts live in the manifest and are independent of
`block_info.zero_order_counts`.

## Match two calculation bases

Use `match-csfs` on adjacent LBL outputs with the manifest from their split.
The matcher verifies both descriptor/header bindings and recomputes the ordered
block digests in `source_peel`. Each verified block uses the correspondence
`i → i` for its parent prefix.

```fish
rcsfs match-csfs runAS1_desc.parquet runAS2_desc.parquet \
    --manifest runAS3_desc.lbl-prefix.json --json
```

Omit `--manifest` for independent descriptors. Exact matching compares complete
V3 rows in a shared peel order. Supply `--block SOURCE=TARGET` for each pair
that needs explicit alignment, using zero-based block indices. An ambiguous
block, duplicate identity in a paired block, or incompatible orbital order
marks the affected block for full computation.

For two selections from the same pool, `rcsfs.match_pool_csfs` takes the bound
pool SHA-256 and one list of full-pool ordinals per selection, in descriptor row
order. The matcher checks each ordinal against the actual V3 row and verifies
that each subset block comes from one distinct full-pool block. The selection
can have changed row order or block order. GraspKit Tools reads the SHA-256 and
ordinals from the published sampled index bindings.

All three paths return `rcsfs.basis-match.v1`. Block and row indices start at
zero. The `source` and `target` block ranges give `block_index`, global
`start_row`, and `length`. A missing side is `null`. When present,
`origin_block` identifies the explicit block in the split source or full pool.
The ordered `common_peel` and its two index maps give the peel correspondence.
Target blocks come first in target order, followed by source-only blocks in
source order.

| `rows.kind` | Row correspondence |
| --- | --- |
| `prefix` | `common_prefix_rows` rows match at the same block-local position. The added rows extend from that length to the end of the target block. |
| `rows` | `common` contains `[source, target]` block-local row pairs in target order. `added` and `removed` list target and source block-local rows, respectively. |
| `recompute` | `reason` identifies why the block has no verified correspondence. |

The matcher rejects mismatched file bindings, different electron counts or
closed cores, and zero-first inputs. A downstream calculation must still check
the physical settings, phase conventions, and coverage of the old pair data.

## Python grouping and data selection

```python
from rcsfs import read_csfs, select_csfs

header, frame = read_csfs(
    "calculation_desc.parquet",
    include_block_id=True,
    include_coupling_signature=True,
)
select_csfs("calculation_desc.parquet", "selected_desc.parquet", [0])
```

`idx` is the zero-based source ordinal. The optional `coupling_signature`
column is `List(Int32)`. At each occupied peel position it takes the canonical
printed intermediate `2K`, the printed subshell `2J`, or zero, in that order.
The last entry is physical total `2J`. A pure closed core has signature `[0]`.
Use `block_id` when grouping signatures and use complete V3 rows on a common
ordered basis or original ordinals for exact selection.

Selection and splitting preserve source block order and update the bound header.
For partitioned inputs, selection and the Python active-space filters count the surviving
zero-order prefix rows per block. A retained block can have a zero count.
Whole-block splits preserve the original count. Merge preserves counts when each
input provides them. Zero-first builds counts from the reference for each block.

## Rebuild the acceptance sample

Run this from the checkout's `rCSFs` directory with its V3 CLI on `PATH`.

```fish
set -l rcsfs_source (pwd)
mkdir -p ../temp/tests/descriptor-v3-example
cd ../temp/tests/descriptor-v3-example
rcsfs convert "$rcsfs_source/tests/fixtures/descriptor_v3.c" basis_desc.parquet
rcsfs info basis_desc.parquet --json
```

The sample lists `1s`, `2s`, `3s` and `4s` in the peel table. Each orbital
tuple gives occupation, seniority, `2Jᵢ+1` and `2Kᵢ+1`, in that order.

| Row | 1s | 2s | 3s | 4s | Total `2J+1` | Parity |
| --- | --- | --- | --- | --- | ---: | ---: |
| `1s² 2s¹ 3s¹ 4s¹`, `K=0` at `3s` | (2,0,1,1) | (1,1,2,2) | (1,1,2,1) | (1,1,2,2) | 2 | +1 |
| `1s² 2s¹ 3s¹ 4s¹`, `K=1` at `3s` | (2,0,1,1) | (1,1,2,2) | (1,1,2,3) | (1,1,2,2) | 2 | +1 |
| `1s² 2s² 3s¹ 4s⁰` | (2,0,1,1) | (2,0,1,1) | (1,1,2,2) | (0,0,1,2) | 2 | +1 |

The explicit block lengths are `[2, 1]`.
