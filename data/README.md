# Data layout

Raw and licensed data are intentionally excluded from Git.

```text
data/raw/
├── UCI-HAR/
├── MHEALTH/
├── PAMAP2/
└── IEMOCAP/
```

Set `MSL_DATA_ROOT` to use another location. Otherwise the loaders use
`data/raw/` relative to the repository root. IEMOCAP-derived feature caches
are stored under `data/raw/IEMOCAP/processed/` and are reproducible from the
licensed source material. See the repository README and `FORMAL_PROTOCOL.md`
for the formal workflow.
