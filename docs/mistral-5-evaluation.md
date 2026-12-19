# Mistral 5 Flash and Nano evaluation

Both models used their documented default of High reasoning and streamed structured output via Document QnA. The pipeline submitted the full PDF and its JSON Schema. All 470 documents per model produced a result within 30 minutes, so the 30-minute and 3-hour scores are identical.

The public ExtractBench scorer at `fd2081e` reproduced the saved scores on the pinned datasets. Costs use Mistral's published API rates for standard input, cached input, and output tokens. USD per page averages each document's cost per page.

Latency includes upload, inference, and PDF preparation. The preparation time for oversized PDFs was estimated from GitHub Actions logs and added to the measured document times before calculating the aggregate and split statistics.

[Pipelines](pipelines.md#extract-pipelines-extractbench) · [Mistral pricing](https://docs.mistral.ai/resources/release-notes/2026-12-17-mistral-5-nano-and-flash-public-preview)

## ExtractBench v1.2

[Dataset revision](https://huggingface.co/datasets/llamaindex/ExtractBench/tree/d56cdd69b8baa247d18b6db592309cdb7e3dadfd)

| Model | Split | Documents | Perfect | Value F1 | USD/page | Mean seconds | p50 seconds | p95 seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Flash | All | 370 | 97 | 91.77% | 0.002965 | 43.5 | 25.7 | 143.2 |
| Flash | Short | 252 | 79 | 94.48% | 0.003949 | 27.9 | 19.1 | 76.9 |
| Flash | Medium | 98 | 17 | 94.02% | 0.000915 | 65.0 | 46.7 | 163.7 |
| Flash | Long | 20 | 1 | 46.72% | 0.000615 | 134.3 | 111.1 | 660.0 |
| Nano | All | 370 | 94 | 91.56% | 0.001888 | 43.1 | 24.4 | 140.1 |
| Nano | Short | 252 | 78 | 94.12% | 0.002540 | 25.5 | 18.4 | 69.2 |
| Nano | Medium | 98 | 15 | 94.41% | 0.000518 | 63.4 | 39.1 | 175.4 |
| Nano | Long | 20 | 1 | 45.32% | 0.000394 | 165.0 | 92.0 | 1135.9 |

Total chat cost was $4.8512 for Flash and $2.9048 for Nano.

## ExtractBench Pro

[Dataset revision](https://huggingface.co/datasets/llamaindex/ExtractBenchPro/tree/fdf734a4d241a011bb262948b90cd7fbdf9d9ed7)

| Model | Split | Documents | Perfect | Value F1 | USD/page | Mean seconds | p50 seconds | p95 seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Flash | All | 100 | 10 | 60.03% | 0.003130 | 182.9 | 180.5 | 351.0 |
| Flash | Interpretation Rules | 22 | 2 | 82.04% | 0.001226 | 180.9 | 180.1 | 351.0 |
| Flash | Custom Terminology | 14 | 3 | 95.07% | 0.000994 | 165.9 | 176.4 | 274.5 |
| Flash | Conditional Aggregation | 12 | 4 | 70.13% | 0.001255 | 118.9 | 106.9 | 290.7 |
| Flash | Relational Diagrams | 20 | 0 | 35.81% | 0.002846 | 249.3 | 255.4 | 378.9 |
| Flash | Charts And Maps | 25 | 1 | 50.28% | 0.002880 | 215.0 | 199.4 | 323.0 |
| Flash | Long Single Pages | 7 | 0 | 7.53% | 0.018306 | 28.7 | 27.3 | 39.7 |
| Nano | All | 100 | 10 | 57.27% | 0.001683 | 173.8 | 157.9 | 387.4 |
| Nano | Interpretation Rules | 22 | 2 | 80.67% | 0.000688 | 177.8 | 165.5 | 347.5 |
| Nano | Custom Terminology | 14 | 4 | 94.27% | 0.000624 | 162.0 | 149.9 | 324.0 |
| Nano | Conditional Aggregation | 12 | 4 | 64.61% | 0.000792 | 112.3 | 105.0 | 323.2 |
| Nano | Relational Diagrams | 20 | 0 | 33.64% | 0.001759 | 238.1 | 235.2 | 415.2 |
| Nano | Charts And Maps | 25 | 0 | 45.11% | 0.001377 | 197.6 | 170.1 | 435.5 |
| Nano | Long Single Pages | 7 | 0 | 8.17% | 0.009326 | 22.2 | 22.6 | 26.9 |

Total chat cost was $3.9617 for Flash and $2.3835 for Nano.
