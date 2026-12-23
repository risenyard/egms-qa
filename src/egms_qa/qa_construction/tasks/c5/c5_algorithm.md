# C5: Combined spatial flags

## Task overview

C5 combines overall motion and local spatial evidence. It reads [B61 monitoring trigger](../b6/b6_algorithm.md), [C33 front strength](../c3/c3_algorithm.md), [B22 mean subsidence band](../b2/b2_algorithm.md), and [B35 local motion strength](../b3/b3_algorithm.md). The resulting labels describe monitoring evidence, rather than an assessed probability of damage.

| Task | Type | Output and relationship |
|---|---|---|
| C51 Combined extreme-motion and differential-velocity level | Combined classification | Uses the monitoring-trigger and front-strength classes to assign no, standard, or high monitoring priority. |
| C52 High local velocity under low mean subsidence | Yes/no classification | Flags strong local motion when the mean subsidence band is low or low-mid. Complements C51 with evidence that an average can obscure. |

[Task index](../README.md) · [Published table](https://huggingface.co/datasets/risenyard/egms-qa-dataset/blob/main/artifacts/reference_tables/c5/c5_final_table.csv) · [Implementation](c5_compute.py) · [Run the task system](../README.md#run-the-task-system)

## Algorithm steps

### Rules

C51:

```text
if B61_extreme_velocity_or_acceleration_flag == no:
    C51_combined_extreme_motion_and_differential_velocity_level = none
elif C33_differential_velocity_class == very_sharp:
    C51_combined_extreme_motion_and_differential_velocity_level = high
else:
    C51_combined_extreme_motion_and_differential_velocity_level = standard
```

C52:

```text
if B22_mean_subsidence_class in {low, low_mid}
and B35_velocity_tail_quintile_class in {high, very_high}:
    C52_high_local_velocity_under_low_mean_subsidence = yes
else:
    C52_high_local_velocity_under_low_mean_subsidence = no
```

## Results

The following summaries use all 10,000 rows of the
[published reference table](https://huggingface.co/datasets/risenyard/egms-qa-dataset/blob/main/artifacts/reference_tables/c5/c5_final_table.csv). Numeric summaries use finite
values. Missing targets are reported separately. In numeric tables, p05 and p95
are the 5th and 95th percentiles.

### C51 label distribution

| label | count | share |
|---|---:|---:|
| `none` | 9,405 | 94.05% |
| `high` | 396 | 3.96% |
| `standard` | 199 | 1.99% |

### C52 label distribution

| label | count | share |
|---|---:|---:|
| `no` | 9,593 | 95.93% |
| `yes` | 407 | 4.07% |
