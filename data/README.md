# Data pipeline

All sources are public. The scripts put their inputs and working tables in this folder; none of them is stored in the
repository.

- bioRxiv and medRxiv: the public API (metadata, all versions) and the requester-pays text-and-data-mining bucket (JATS
  full text)
- NIH RePORTER v2 API
- OpenAlex snapshot of 26 June 2026
- Research Organization Registry (ROR) affiliation matching

Run the steps in this order from the root of the repository, with `uv run` before each command. The download and
extraction steps can be split into parts (`--shard`, `--part`).

| Step | Command | Output (`data/interim/` unless noted) |
|---|---|---|
| Preprint metadata, all versions | `python -m pulse.fetch_rxiv biorxiv 2017-01 2026-10`; `python -m pulse.fetch_rxiv medrxiv 2019-06 2026-10` | `data/raw/` |
| JATS full text (AWS credentials required) | `python -m pulse.fetch_s3 list <server>`; `python -m pulse.fetch_s3 get <server> --shard i --nshards n` | `data/jats/` |
| Parsed JATS | `python -m pulse.parse_jats <server>` | `<server>_jats.parquet` |
| Institution countries | `python -m pulse.ror biorxiv medrxiv [--shard i --nshards n]` | `ror_cache*.json` |
| Analysis table, one row per first version | `python -m pulse.build <server>` | `<server>_v1.parquet` |
| DOI lists for OpenAlex | `python -m pulse.build dois` | `rxiv_dois.csv`, `pub_dois.parquet` |
| OpenAlex extracts | `OPENALEX_SNAPSHOT=<path> python src/pulse/oa_dump.py <match\|firstyear\|nihawards\|authornames\|nihacks\|pubinfo\|pubabs> [--part i --nparts n]`, then `python src/pulse/oa_dump.py reduce --kind <kind>` | `oa_*.parquet`, `nih_awards.parquet` |
| NIH awards | `python -m pulse.reporter` | `reporter_awards.parquet` |
| Investigator links | `python -m pulse.pi_design link` | `pi_links.parquet` |
| bioRxiv 2013-2016 | `python -m pulse.pre2017 fetch`; `python -m pulse.pre2017 ror <i> <n>` | `data/raw_pre2017/` |
