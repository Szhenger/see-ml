| Slice | Product files | read in full | Test files | full | partial | not read | unlisted |
|---|---:|---:|---:|---:|---:|---:|---:|
| S01-frontend | 38 | 38 | 12 | 1 | 0 | 11 | 0 |
| S02-analysis | 34 | 34 | 3 | 3 | 0 | 0 | 0 |
| S03-backend | 12 | 12 | 3 | 0 | 3 | 0 | 0 |
| S04-driver | 7 | 7 | 9 | 1 | 3 | 5 | 0 |
| S05-source | 23 | 23 | 6 | 3 | 3 | 0 | 0 |
| S06-tokenizer | 11 | 10 | 5 | 5 | 0 | 0 | 0 |
| S07-verifier-loader | 11 | 11 | 7 | 3 | 4 | 0 | 0 |
| S08a-engine | 2 | 2 | 2 | 0 | 1 | 1 | 0 |
| S08b-host-profiler | 9 | 9 | 4 | 3 | 1 | 0 | 0 |
| S09-cpu-kernels | 12 | 12 | 1 | 0 | 1 | 0 | 0 |
| S10-metal | 6 | 6 | 4 | 1 | 1 | 2 | 0 |
| S11-data-storage | 15 | 15 | 5 | 0 | 0 | 5 | 0 |
| S12a-tools-export-pack | 7 | 6 | 3 | 3 | 0 | 0 | 0 |
| S12b-tools-certify-distill | 2 | 2 | 12 | 1 | 4 | 7 | 0 |
| S13a-frontier-exec | 1 | 1 | 1 | 0 | 1 | 0 | 0 |
| S13b-frontier-run-bench | 5 | 5 | 7 | 0 | 1 | 6 | 0 |
| S14-cli-ci-build | 10 | 9 | 14 | 14 | 0 | 0 | 0 |
| **all** | 205 | 202 | 98 | 38 | 23 | 37 | 0 |

Product files not read in full:
- S06-tokenizer: source/tokenizer/unicode_tables.h (PARTIAL)
- S12a-tools-export-pack: tool/seeml/abi.json (PARTIAL)
- S14-cli-ci-build: tool/create_next_project.sh (PARTIAL)
