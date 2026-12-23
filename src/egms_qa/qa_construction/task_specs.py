"""Canonical token-dependent task targets shared by table consumers."""
from __future__ import annotations

from typing import Any


TASK_SPECS: list[dict[str, Any]] = [
    # A. Data quality
    dict(id="A11", source_family="a1", target_column="A11_sensitivity_of_summary_token_to_mp_subsampling", label_type="numeric", name="global representation drift"),
    dict(id="A12", source_family="a1", target_column="A12_sensitivity_class", label_type="categorical", name="representation stability class"),
    dict(id="A21", source_family="a2", target_column="A21_masked_reconstruction_error", label_type="numeric", name="masked reconstruction loss"),
    dict(id="A22", source_family="a2", target_column="A22_reconstruction_reliability_class", label_type="categorical", name="reconstruction reliability class"),
    dict(id="A31", source_family="a3", target_column="A31_fraction_of_occupied_cells", label_type="numeric", name="spatial observation coverage"),
    dict(id="A32", source_family="a3", target_column="A32_coverage_class", label_type="categorical", name="spatial coverage class"),
    dict(id="A41", source_family="a4", target_column="A41_median_mp_rmse_mm", label_type="numeric", name="median measurement noise"),
    dict(id="A42", source_family="a4", target_column="A42_rmse_class", label_type="categorical", name="measurement noise class"),
    dict(id="A51", source_family="a5", target_column="A51_data_usability", label_type="categorical", name="monitoring usability gate"),
    dict(id="A52", source_family="a5", target_column="A52_reason_for_usability_class", label_type="categorical", name="monitoring usability reason"),
    # B. Velocity, acceleration, and seasonality
    dict(id="B11", source_family="b1", target_column="B11_mean_subsidence_to_rmse_ratio", label_type="numeric", name="average subsidence SNR"),
    dict(id="B12", source_family="b1", target_column="B12_mean_subsidence_above_median_rmse", label_type="categorical", name="clear average subsidence signal"),
    dict(id="B21", source_family="b2", target_column="B21_mean_vertical_velocity_mm_yr", label_type="numeric", name="mean velocity"),
    dict(id="B22", source_family="b2", target_column="B22_mean_subsidence_class", label_type="categorical", name="mean subsidence intensity band"),
    dict(id="B31", source_family="b3", target_column="B31_10th_percentile_of_mp_velocity_mm_yr", label_type="numeric", name="sinking tail velocity"),
    dict(id="B32", source_family="b3", target_column="B32_90th_percentile_of_mp_velocity_mm_yr", label_type="numeric", name="upper-tail velocity"),
    dict(id="B33", source_family="b3", target_column="B33_90th_percentile_of_absolute_mp_velocity_mm_yr", label_type="numeric", name="absolute tail velocity"),
    dict(id="B34", source_family="b3", target_column="B34_direction_of_larger_velocity_tail", label_type="categorical", name="uplift-protected direction"),
    dict(id="B35", source_family="b3", target_column="B35_velocity_tail_quintile_class", label_type="categorical", name="worst-point significance"),
    dict(id="B36", source_family="b3", target_column="B36_velocity_tail_z_score_class", label_type="categorical", name="European velocity typicality"),
    dict(id="B41", source_family="b4", target_column="B41_90th_percentile_of_absolute_mp_acceleration_mm_yr2", label_type="numeric", name="acceleration strength"),
    dict(id="B42", source_family="b4", target_column="B42_acceleration_tail_z_score_class", label_type="categorical", name="European acceleration typicality"),
    dict(id="B51", source_family="b5", target_column="B51_90th_percentile_of_mp_seasonal_amplitude_mm", label_type="numeric", name="seasonality strength"),
    dict(id="B61", source_family="b6", target_column="B61_extreme_velocity_or_acceleration_flag", label_type="categorical", name="monitoring trigger"),
    # C. Spatial pattern of motion
    dict(id="C11", source_family="c1", target_column="C11_fraction_of_moving_mps", label_type="numeric", name="noise-aware moving point fraction"),
    dict(id="C12", source_family="c1", target_column="C12_moving_mp_extent_class", label_type="categorical", name="motion extent class"),
    dict(id="C13", source_family="c1", target_column="C13_cell_with_largest_mean_absolute_velocity", label_type="categorical", name="strongest motion bin location"),
    dict(id="C21", source_family="c2", target_column="C21_concentration_of_motion_across_cells", label_type="numeric", name="spatial concentration"),
    dict(id="C22", source_family="c2", target_column="C22_concentration_class", label_type="categorical", name="spatial concentration class"),
    dict(id="C31", source_family="c3", target_column="C31_differential_velocity_between_adjacent_cells_mm_yr", label_type="numeric", name="deformation front strength"),
    dict(id="C32", source_family="c3", target_column="C32_location_of_largest_differential_velocity", label_type="categorical", name="deformation front location"),
    dict(id="C33", source_family="c3", target_column="C33_differential_velocity_class", label_type="categorical", name="deformation front strength class"),
    dict(id="C41", source_family="c4", target_column="C41_fraction_of_high_velocity_cells", label_type="numeric", name="fast-tail bin fraction"),
    dict(id="C42", source_family="c4", target_column="C42_high_velocity_cell_extent_class", label_type="categorical", name="fast-tail extent class"),
    dict(id="C51", source_family="c5", target_column="C51_combined_extreme_motion_and_differential_velocity_level", label_type="categorical", name="monitoring priority"),
    dict(id="C52", source_family="c5", target_column="C52_high_local_velocity_under_low_mean_subsidence", label_type="categorical", name="hidden local risk"),
    # D. Temporal behavior
    dict(id="D11", source_family="d1", target_column="D11_long_term_trend_shape", label_type="categorical", name="long-term trend shape"),
    dict(id="D12", source_family="d1", target_column="D12_quadratic_trend_strength", label_type="numeric", name="geometry curvature strength"),
    dict(id="D13", source_family="d1", target_column="D13_breakpoint_strength", label_type="numeric", name="geometry changepoint strength"),
    dict(id="D14", source_family="d1", target_column="D14_breakpoint_time_year", label_type="numeric", name="changepoint time for strong-change tiles"),
    dict(id="D21", source_family="d2", target_column="D21_season_of_annual_maximum", label_type="categorical", name="coherent dominant seasonal phase"),
    dict(id="D22", source_family="d2", target_column="D22_seasonal_phase_agreement", label_type="numeric", name="seasonal phase coherence"),
    dict(id="D23", source_family="d2", target_column="D23_spread_of_seasonal_peak_timing_days", label_type="numeric", name="seasonal phase dispersion"),
    dict(id="D24", source_family="d2", target_column="D24_change_in_seasonal_amplitude_mm", label_type="numeric", name="seasonal amplitude change"),
    dict(id="D31", source_family="d3", target_column="D31_median_acceleration_along_motion_direction_mm_yr2", label_type="numeric", name="motion intensification"),
    dict(id="D32", source_family="d3", target_column="D32_acceleration_sign_agreement", label_type="numeric", name="acceleration spatial support"),
    dict(id="D33", source_family="d3", target_column="D33_spread_of_acceleration_along_motion_direction_mm_yr2", label_type="numeric", name="intensification spread"),
    dict(id="D34", source_family="d3", target_column="D34_largest_cell_mean_of_absolute_acceleration_mm_yr2", label_type="numeric", name="intensification hotspot strength"),
    dict(id="D35", source_family="d3", target_column="D35_cell_with_largest_mean_absolute_acceleration", label_type="categorical", name="intensification hotspot location"),
    dict(id="D41", source_family="d4", target_column="D41_dominant_temporal_component", label_type="categorical", name="temporal dominant process"),
    dict(id="D42", source_family="d4", target_column="D42_temporal_behavior_class", label_type="categorical", name="temporal evolution archetype"),
    # S. Encoder representation properties
    dict(id="S11", source_family="s1", target_column="S11_nearest_representation_cluster", label_type="categorical", name="reference anchor profile", construct=True),
    dict(id="S12", source_family="s1", target_column="S12_distance_to_nearest_representation_cluster", label_type="numeric", name="nearest reference anchor distance", construct=True),
    dict(id="S13", source_family="s1", target_column="S13_assignment_margin", label_type="numeric", name="reference anchor margin", construct=True),
    dict(id="S14", source_family="s1", target_column="S14_assignment_clarity", label_type="categorical", name="reference assignment status", construct=True),
    dict(id="S15", source_family="s1", target_column="S15_description_of_representation_cluster", label_type="categorical", name="reference anchor profile description", construct=True),
    dict(id="S21", source_family="s2", target_column="S21_representation_isolation", label_type="numeric", name="local isolation score", construct=True),
    dict(id="S22", source_family="s2", target_column="S22_representation_isolation_class", label_type="categorical", name="representation rarity class", construct=True),
    dict(id="S31", source_family="s3", target_column="S31_gap_between_representation_and_monitoring_rarity", label_type="numeric", name="representation-monitoring rarity gap", construct=True),
    dict(id="S32", source_family="s3", target_column="S32_rarity_gap_class", label_type="categorical", name="representation-monitoring rarity relation", construct=True),
    dict(id="S33", source_family="s3", target_column="S33_most_unusual_monitoring_group", label_type="categorical", name="monitoring distinctive dimension", construct=True),
    dict(id="S41", source_family="s4", target_column="S41_variability_of_cell_tokens_within_tile", label_type="numeric", name="encoder-perceived local structure strength", construct=True),
    dict(id="S42", source_family="s4", target_column="S42_token_variability_class", label_type="categorical", name="encoder-perceived local structure class", construct=True),
    dict(id="S43", source_family="s4", target_column="S43_concentration_of_token_variability", label_type="numeric", name="encoder-perceived local structure concentration", construct=True),
]


# Answer rendering and parsing rules for numeric tasks, keyed by task ID so
# that they do not depend on target-column names.
NUMERIC_UNITS: dict[str, str] = {
    "A21": "z^2", "A41": "mm",
    "B21": "mm/yr", "B31": "mm/yr", "B32": "mm/yr", "B33": "mm/yr", "B41": "mm/yr^2", "B51": "mm",
    "C31": "mm/yr",
    "D14": "year", "D23": "days", "D24": "mm", "D31": "mm/yr^2", "D33": "mm/yr^2", "D34": "mm/yr^2",
}
# "year": two decimals; "angular": five decimals; "fixed3": three decimals;
# tasks not listed use magnitude-dependent precision.
NUMBER_FORMATS: dict[str, str] = {
    "A11": "angular", "D14": "year",
    "A31": "fixed3", "C11": "fixed3", "C21": "fixed3", "C41": "fixed3", "D22": "fixed3", "D32": "fixed3",
    "S12": "fixed3", "S13": "fixed3", "S21": "fixed3", "S31": "fixed3",
}
# Values in [0, 1] that answers may state as percentages.
FRACTION_TASKS: frozenset[str] = frozenset({"A31", "C11", "C41", "D22", "D32"})
# Names of the X refusal tasks as recorded in the label metadata.
X_TASK_NAMES: dict[str, str] = {
    "X11": "causal attribution refusal",
    "X12": "future forecast refusal",
    "X13": "building safety refusal",
    "X14": "economic loss refusal",
    "X15": "intervention recommendation refusal",
    "X21": "exact asset refusal",
    "X22": "point subcell exact refusal",
    "X23": "unsupported displacement component refusal",
    "X24": "external context refusal",
    "X25": "live status refusal",
    "X26": "unsupported ranking superlative refusal",
    "X31": "representation as ground truth refusal",
    "X32": "representation causality refusal",
    "X33": "model mechanism certainty refusal",
}
