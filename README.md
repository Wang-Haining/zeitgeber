# zeitgeber

Analysis code and aggregate results for *Funding deadlines act as a zeitgeber for science* (Haining Wang and Jing Su).
The study follows bioRxiv and medRxiv preprints around the due dates of NIH applications, using public records only.

- [`results/`](results/) holds the estimates behind the paper, with the command that writes each file.
- [`data/`](data/) gives the public sources and the data pipeline, from download to analysis tables.
- `src/pulse/` holds the code.

## Running the code

Python 3.12 or later, with [uv](https://docs.astral.sh/uv/). Run every command from the root of the repository:

```bash
uv sync
uv run python -m pulse.conv_model     # reads only results/
```

The other analyses need the data pipeline first. Steps that read the full corpus use up to 160 GB of memory.

## License

MIT
