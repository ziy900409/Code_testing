# EMG source completeness verification

This audit reads source files and saved summaries. It does not recompute EMG or run new scientific hypothesis tests.

Eight synthetic regression tests passed with no failures or errors. UTF-8 Python syntax checks passed. The captured test output and source hashes are in REGRESSION.json.

The tests cover exact recording stems, source filenames stored in subject columns, ambiguous aliases, conflicting source fields and metadata, native filename suffixes, misleading workbook titles, duplicate Excel headers with preserved coordinates, invalid muscle values, condition-average rows, and saved-version differences. Source-linked numeric coverage is tracked separately from metadata-compatible coverage.

The research-stage audit records input hashes before and after execution and verifies pinned upstream archives. Private source identities, measurements, and audit findings remain in the research directory. File presence and finite saved values do not establish validated preprocessing, synchronization, or MVC normalization.
