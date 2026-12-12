# Results summary - `full`

Evaluated runs: **43** (groups: {'main': 20, 'contam': 12, 'mixture': 6, 'base': 4, 'unknown': 1})

## 1. Generator x target matrix (seed 42), IFEval prompt-level strict accuracy (%)

|         |   base |   human |   syn-qwen3b |   syn-qwen7b |   syn-llama3b |   syn-llama8b |
|:--------|-------:|--------:|-------------:|-------------:|--------------:|--------------:|
| qwen3b  |   59   |    48.8 |         61   |         59.8 |          59   |          59.1 |
| llama3b |   68.1 |    53.7 |         50.8 |         56.4 |          68.9 |          67.9 |
| qwen7b  |   70.9 |    55.2 |         62   |         70.4 |          62.2 |          61.4 |
| llama8b |   72.8 |    60.6 |         58.6 |         63.5 |          71.2 |          76.3 |

Δ vs. human (percentage points):

|         |   base |   syn-qwen3b |   syn-qwen7b |   syn-llama3b |   syn-llama8b |
|:--------|-------:|-------------:|-------------:|--------------:|--------------:|
| qwen3b  |   10.2 |         12.2 |         11   |          10.2 |          10.4 |
| llama3b |   14.4 |         -3   |          2.7 |          15.2 |          14.2 |
| qwen7b  |   15.7 |          6.8 |         15.2 |           7   |           6.2 |
| llama8b |   12.2 |         -2   |          2.8 |          10.6 |          15.7 |

Instruction-level strict accuracy (%):

|         |   base |   human |   syn-qwen3b |   syn-qwen7b |   syn-llama3b |   syn-llama8b |
|:--------|-------:|--------:|-------------:|-------------:|--------------:|--------------:|
| qwen3b  |   69.3 |    59.8 |         70.1 |         69   |          68.5 |          68.8 |
| llama3b |   77.4 |    65.7 |         61.4 |         66.3 |          77.8 |          76.3 |
| qwen7b  |   78.7 |    66.5 |         71.2 |         78.5 |          71.1 |          70.7 |
| llama8b |   80.6 |    71.3 |         69.7 |         72   |          79.1 |          83   |

## 2. SQuAD v2 answerable validation subset (%, Exact Match / token F1)

| run_id                          | target   | data_key          |   squad_exact_match |   squad_exact_match_trial_std |   squad_f1 |   squad_f1_trial_std |   squad_n_examples |
|:--------------------------------|:---------|:------------------|--------------------:|------------------------------:|-----------:|---------------------:|-------------------:|
| llama3b__base                   | llama3b  | base              |                43.8 |                           0.7 |       67.8 |                  0.5 |               1000 |
| llama3b__human-clean__s42       | llama3b  | human-clean       |                55.2 |                           2.5 |       74.6 |                  1.4 |               1000 |
| llama3b__human__s42             | llama3b  | human             |                54.9 |                           2.5 |       74.1 |                  1.3 |               1000 |
| llama3b__mix-llama3b-25__s42    | llama3b  | mix-llama3b-25    |                53.8 |                           2.1 |       73.6 |                  1.3 |               1000 |
| llama3b__mix-llama3b-50__s42    | llama3b  | mix-llama3b-50    |                53.1 |                           2.6 |       73   |                  1.3 |               1000 |
| llama3b__mix-llama3b-75__s42    | llama3b  | mix-llama3b-75    |                51.1 |                           1.6 |       71.7 |                  0.8 |               1000 |
| llama3b__syn-llama3b__s42       | llama3b  | syn-llama3b       |                52.4 |                           2   |       73.7 |                  1.2 |               1000 |
| llama3b__syn-llama8b__s42       | llama3b  | syn-llama8b       |                65.4 |                           0.8 |       82.9 |                  0.5 |               1000 |
| llama3b__syn-qwen3b__s42        | llama3b  | syn-qwen3b        |                59.5 |                           0.8 |       77.1 |                  0.4 |               1000 |
| llama3b__syn-qwen7b__s42        | llama3b  | syn-qwen7b        |                63.5 |                           1.4 |       80.2 |                  1   |               1000 |
| llama8b__base                   | llama8b  | base              |                58.8 |                           0.5 |       79.9 |                  0.3 |               1000 |
| llama8b__human-clean__s42       | llama8b  | human-clean       |                60.8 |                           1.3 |       79.1 |                  0.8 |               1000 |
| llama8b__human__s42             | llama8b  | human             |                60.7 |                           1   |       79.1 |                  0.8 |               1000 |
| llama8b__syn-llama3b__s42       | llama8b  | syn-llama3b       |                56.1 |                           0.6 |       76.1 |                  0.5 |               1000 |
| llama8b__syn-llama8b__s42       | llama8b  | syn-llama8b       |                70   |                           0.3 |       86.6 |                  0.1 |               1000 |
| llama8b__syn-qwen3b__s42        | llama8b  | syn-qwen3b        |                58.7 |                         nan   |       78.6 |                nan   |               1000 |
| llama8b__syn-qwen7b__s42        | llama8b  | syn-qwen7b        |                58   |                           1.3 |       78.1 |                  0.6 |               1000 |
| qwen3b__base                    | qwen3b   | base              |                62   |                           0.3 |       78.2 |                  0.4 |               1000 |
| qwen3b__human-clean__s42        | qwen3b   | human-clean       |                55.8 |                           2.2 |       75.1 |                  1.4 |               1000 |
| qwen3b__human__s42              | qwen3b   | human             |                57.7 |                           1.4 |       76.3 |                  0.7 |               1000 |
| qwen3b__human__s43              | qwen3b   | human             |                56.4 |                           2.2 |       75.3 |                  1.3 |               1000 |
| qwen3b__mix-qwen3b-25__s42      | qwen3b   | mix-qwen3b-25     |                65.1 |                           1   |       80.1 |                  0.6 |               1000 |
| qwen3b__mix-qwen3b-50__s42      | qwen3b   | mix-qwen3b-50     |                66.8 |                           0.5 |       81   |                  0.1 |               1000 |
| qwen3b__mix-qwen3b-75__s42      | qwen3b   | mix-qwen3b-75     |                69.4 |                           0.6 |       82.5 |                  0.1 |               1000 |
| qwen3b__syn-llama3b__s42        | qwen3b   | syn-llama3b       |                65.3 |                           1.5 |       80.4 |                  0.5 |               1000 |
| qwen3b__syn-llama8b__s42        | qwen3b   | syn-llama8b       |                68.2 |                           1.1 |       82.4 |                  0.6 |               1000 |
| qwen3b__syn-qwen3b__s42         | qwen3b   | syn-qwen3b        |                71.7 |                           1.2 |       84.4 |                  0.5 |               1000 |
| qwen3b__syn-qwen7b__s42         | qwen3b   | syn-qwen7b        |                69.6 |                           1   |       83.1 |                  0.4 |               1000 |
| qwen7b__base                    | qwen7b   | base              |                67.6 |                           0.7 |       84.3 |                  0.1 |               1000 |
| qwen7b__human-clean__s42        | qwen7b   | human-clean       |                57.7 |                           4.2 |       76.4 |                  2.6 |               1000 |
| qwen7b__human__s42              | qwen7b   | human             |                57.5 |                           3.9 |       76.3 |                  2.5 |               1000 |
| qwen7b__syn-llama3b__s42        | qwen7b   | syn-llama3b       |                64.8 |                           2.5 |       81.3 |                  1.6 |               1000 |
| qwen7b__syn-llama8b__s42        | qwen7b   | syn-llama8b       |                69.4 |                           1.3 |       84.1 |                  0.8 |               1000 |
| qwen7b__syn-qwen3b__s42         | qwen7b   | syn-qwen3b        |                68.6 |                           1.2 |       83.7 |                  0.9 |               1000 |
| qwen7b__syn-qwen7b__s42         | qwen7b   | syn-qwen7b        |                72.3 |                           0.5 |       86.4 |                  0.2 |               1000 |
| qwen3b__syn-qwen3b-clean__s42   | qwen3b   | syn-qwen3b-clean  |                71.7 |                           1.2 |       84.4 |                  0.5 |               1000 |
| qwen3b__syn-qwen7b-clean__s42   | qwen3b   | syn-qwen7b-clean  |                69.6 |                           1   |       83.1 |                  0.4 |               1000 |
| llama3b__syn-llama3b-clean__s42 | llama3b  | syn-llama3b-clean |                52.4 |                           2   |       73.7 |                  1.2 |               1000 |
| llama3b__syn-llama8b-clean__s42 | llama3b  | syn-llama8b-clean |                65.4 |                           0.8 |       82.9 |                  0.5 |               1000 |
| qwen7b__syn-qwen3b-clean__s42   | qwen7b   | syn-qwen3b-clean  |                68.6 |                           1.2 |       83.7 |                  0.9 |               1000 |
| qwen7b__syn-qwen7b-clean__s42   | qwen7b   | syn-qwen7b-clean  |                72.3 |                           0.5 |       86.4 |                  0.2 |               1000 |
| llama8b__syn-llama3b-clean__s42 | llama8b  | syn-llama3b-clean |                56.1 |                           0.6 |       76.1 |                  0.5 |               1000 |
| llama8b__syn-llama8b-clean__s42 | llama8b  | syn-llama8b-clean |                70   |                           0.3 |       86.6 |                  0.1 |               1000 |

## 3. Pre-registered hypothesis checks (Sec. 5 of the proposal)

**Metric: prompt_strict**
- H1 *synthetic ≈ human*: 0 of 4 targets are worse with **every** synthetic set -> not rejected
- H2 *same family is better*: cross-family ≥ same-family for 0 of 4 targets -> not rejected
    - qwen3b: same-family mean 60.4 vs cross-family mean 59.1
    - llama3b: same-family mean 68.4 vs cross-family mean 53.6
    - qwen7b: same-family mean 66.2 vs cross-family mean 61.8
    - llama8b: same-family mean 73.8 vs cross-family mean 61.0

**Metric: inst_strict**
- H1 *synthetic ≈ human*: 0 of 4 targets are worse with **every** synthetic set -> not rejected
- H2 *same family is better*: cross-family ≥ same-family for 0 of 4 targets -> not rejected
    - qwen3b: same-family mean 69.5 vs cross-family mean 68.6
    - llama3b: same-family mean 77.1 vs cross-family mean 63.9
    - qwen7b: same-family mean 74.9 vs cross-family mean 70.9
    - llama8b: same-family mean 81.1 vs cross-family mean 70.8

## 4. Key conditions over seeds (mean ± std, prompt-level strict, %)

| target   | data_key    | relation     |   n_seeds |   prompt_strict |   inst_strict |
|:---------|:------------|:-------------|----------:|----------------:|--------------:|
| llama3b  | human       | human        |         1 |            53.7 |          65.7 |
| llama3b  | syn-llama3b | self         |         1 |            68.9 |          77.8 |
| llama3b  | syn-llama8b | same_family  |         1 |            67.9 |          76.3 |
| llama3b  | syn-qwen3b  | cross_family |         1 |            50.8 |          61.4 |
| llama3b  | syn-qwen7b  | cross_family |         1 |            56.4 |          66.3 |
| llama8b  | human       | human        |         1 |            60.6 |          71.3 |
| llama8b  | syn-llama3b | same_family  |         1 |            71.2 |          79.1 |
| llama8b  | syn-llama8b | self         |         1 |            76.3 |          83   |
| llama8b  | syn-qwen3b  | cross_family |         1 |            58.6 |          69.7 |
| llama8b  | syn-qwen7b  | cross_family |         1 |            63.5 |          72   |
| qwen3b   | human       | human        |         1 |            48.8 |          59.8 |
| qwen3b   | syn-llama3b | cross_family |         1 |            59   |          68.5 |
| qwen3b   | syn-llama8b | cross_family |         1 |            59.1 |          68.8 |
| qwen3b   | syn-qwen3b  | self         |         1 |            61   |          70.1 |
| qwen3b   | syn-qwen7b  | same_family  |         1 |            59.8 |          69   |
| qwen7b   | human       | human        |         1 |            55.2 |          66.5 |
| qwen7b   | syn-llama3b | cross_family |         1 |            62.2 |          71.1 |
| qwen7b   | syn-llama8b | cross_family |         1 |            61.4 |          70.7 |
| qwen7b   | syn-qwen3b  | same_family  |         1 |            62   |          71.2 |
| qwen7b   | syn-qwen7b  | self         |         1 |            70.4 |          78.5 |

## 5. Ablation 1 - contamination check

| target   | data_key    |   n_flagged |   frac_flagged | reused_original_run   |   prompt_strict_original |   prompt_strict_clean |   prompt_strict_delta |
|:---------|:------------|------------:|---------------:|:----------------------|-------------------------:|----------------------:|----------------------:|
| llama3b  | human       |           2 |          0.001 | False                 |                     53.7 |                  49.7 |                  -4   |
| llama8b  | human       |           2 |          0.001 | False                 |                     60.6 |                  61.6 |                   0.9 |
| qwen3b   | human       |           2 |          0.001 | False                 |                     48.8 |                  49.5 |                   0.7 |
| qwen7b   | human       |           2 |          0.001 | False                 |                     55.2 |                  56.1 |                   0.9 |
| qwen3b   | syn-qwen3b  |           0 |          0     | True                  |                     61   |                  61   |                   0   |
| qwen3b   | syn-qwen7b  |           0 |          0     | True                  |                     59.8 |                  59.8 |                   0   |
| llama3b  | syn-llama3b |           0 |          0     | True                  |                     68.9 |                  68.9 |                   0   |
| llama3b  | syn-llama8b |           0 |          0     | True                  |                     67.9 |                  67.9 |                   0   |
| qwen7b   | syn-qwen3b  |           0 |          0     | True                  |                     62   |                  62   |                   0   |
| qwen7b   | syn-qwen7b  |           0 |          0     | True                  |                     70.4 |                  70.4 |                   0   |
| llama8b  | syn-llama3b |           0 |          0     | True                  |                     71.2 |                  71.2 |                   0   |
| llama8b  | syn-llama8b |           0 |          0     | True                  |                     76.3 |                  76.3 |                   0   |

## 6. Ablation 2 - human/synthetic mixtures (prompt-level strict, %)

| target   |    0 |   25 |   50 |   75 |   100 |
|:---------|-----:|-----:|-----:|-----:|------:|
| llama3b  | 53.7 | 64.1 | 67.2 | 67.9 |  68.9 |
| qwen3b   | 48.8 | 55.1 | 57.6 | 59.5 |  61   |

Figures: `figures/fig1_generator_target_matrix.png`, `figures/fig2_bars_by_target.png`, `figures/fig3_mixture_curves.png`, `figures/fig4_all_metrics.png`