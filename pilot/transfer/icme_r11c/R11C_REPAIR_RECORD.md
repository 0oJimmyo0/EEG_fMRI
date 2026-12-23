# ICME-R11C Implementation Repair Record

## Repair 001 — acquisition file selector counted functional `events.tsv`
- **Detected before any participant payload download:** first acquisition attempt on frozen order position 1 raised `selected count unexpected 7 1` in `r11c_acquire_screen.py` because the generic suffix filter `_task-classicalMusic_events.tsv` matched both `eeg/*_events.tsv` and `func/*_events.tsv`.
- **Root cause:** selector did not restrict event suffix matching to the `/eeg/` directory.
- **Repair:** selector now explicitly requires `/eeg/` for the five EEG/events metadata files and `/func/` for `bold.json`; still exactly 6 primary files + 16KB BOLD partial header. No protocol/config/threshold change; no participant signal was downloaded before repair.
- **Preservation:** original script preserved at `attempts/r11c_acquire_screen_v1_original.py`; manifest script hash updated with repair note.
