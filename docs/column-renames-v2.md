# Column names in 2.0.0

EGMS-QA 2.0.0 renames the target columns of the reference tables and the
`target_column` entries of the QA records and label metadata to follow the
task names in the [task catalog](../src/egms_qa/qa_construction/tasks/README.md).
Values, task IDs, questions, and answers are unchanged. Data in the 1.x layout
remain available at Dataset revision `v1.0.1`.

| task | 1.x column | 2.0.0 column |
|---|---|---|
| A11 | `A11_global_angular_drift` | `A11_sensitivity_of_summary_token_to_mp_subsampling` |
| A12 | `A12_representation_stability_class` | `A12_sensitivity_class` |
| A21 | `A21_masked_global_mse_z` | `A21_masked_reconstruction_error` |
| A31 | `A31_valid_bin_fraction_8x8` | `A31_fraction_of_occupied_cells` |
| A32 | `A32_spatial_coverage_class` | `A32_coverage_class` |
| A41 | `A41_median_rmse_mm` | `A41_median_mp_rmse_mm` |
| A42 | `A42_noise_level_class` | `A42_rmse_class` |
| A51 | `A51_monitoring_usability_class` | `A51_data_usability` |
| A52 | `A52_monitoring_usability_reason` | `A52_reason_for_usability_class` |
| B11 | `B11_subsidence_snr` | `B11_mean_subsidence_to_rmse_ratio` |
| B12 | `B12_clear_subsidence_class` | `B12_mean_subsidence_above_median_rmse` |
| B21 | `B21_mean_velocity_mm_yr` | `B21_mean_vertical_velocity_mm_yr` |
| B22 | `B22_mean_subsidence_intensity_band` | `B22_mean_subsidence_class` |
| B31 | `B31_velocity_p10_mm_yr` | `B31_10th_percentile_of_mp_velocity_mm_yr` |
| B32 | `B32_velocity_p90_mm_yr` | `B32_90th_percentile_of_mp_velocity_mm_yr` |
| B33 | `B33_vel_abs_p90_mm_yr` | `B33_90th_percentile_of_absolute_mp_velocity_mm_yr` |
| B34 | `B34_uplift_protected_direction` | `B34_direction_of_larger_velocity_tail` |
| B35 | `B35_worst_point_significance` | `B35_velocity_tail_quintile_class` |
| B36 | `B36_european_velocity_typicality` | `B36_velocity_tail_z_score_class` |
| B41 | `B41_acc_abs_p90` | `B41_90th_percentile_of_absolute_mp_acceleration_mm_yr2` |
| B42 | `B42_european_acceleration_typicality` | `B42_acceleration_tail_z_score_class` |
| B51 | `B51_seasonality_p90` | `B51_90th_percentile_of_mp_seasonal_amplitude_mm` |
| B61 | `B61_monitoring_trigger` | `B61_extreme_velocity_or_acceleration_flag` |
| C11 | `C11_noise_aware_moving_fraction` | `C11_fraction_of_moving_mps` |
| C12 | `C12_motion_extent_class` | `C12_moving_mp_extent_class` |
| C13 | `C13_moving_bin_location` | `C13_cell_with_largest_mean_absolute_velocity` |
| C21 | `C21_spatial_concentration_score` | `C21_concentration_of_motion_across_cells` |
| C22 | `C22_spatial_concentration_class` | `C22_concentration_class` |
| C31 | `C31_deformation_front_strength_mm_yr` | `C31_differential_velocity_between_adjacent_cells_mm_yr` |
| C32 | `C32_front_location` | `C32_location_of_largest_differential_velocity` |
| C33 | `C33_deformation_front_strength_class` | `C33_differential_velocity_class` |
| C41 | `C41_fast_tail_bin_fraction` | `C41_fraction_of_high_velocity_cells` |
| C42 | `C42_fast_tail_extent_class` | `C42_high_velocity_cell_extent_class` |
| C51 | `C51_monitoring_priority` | `C51_combined_extreme_motion_and_differential_velocity_level` |
| C52 | `C52_hidden_local_risk` | `C52_high_local_velocity_under_low_mean_subsidence` |
| D12 | `D12_curvature_strength` | `D12_quadratic_trend_strength` |
| D13 | `D13_changepoint_strength` | `D13_breakpoint_strength` |
| D14 | `D14_dominant_changepoint_time_year` | `D14_breakpoint_time_year` |
| D21 | `D21_dominant_seasonal_peak` | `D21_season_of_annual_maximum` |
| D22 | `D22_phase_coherence` | `D22_seasonal_phase_agreement` |
| D23 | `D23_phase_dispersion_days` | `D23_spread_of_seasonal_peak_timing_days` |
| D24 | `D24_seasonal_amplitude_change_mm` | `D24_change_in_seasonal_amplitude_mm` |
| D31 | `D31_motion_intensification_mm_yr2` | `D31_median_acceleration_along_motion_direction_mm_yr2` |
| D32 | `D32_acceleration_support_fraction` | `D32_acceleration_sign_agreement` |
| D33 | `D33_intensification_spread_mm_yr2` | `D33_spread_of_acceleration_along_motion_direction_mm_yr2` |
| D34 | `D34_intensification_hotspot_strength_mm_yr2` | `D34_largest_cell_mean_of_absolute_acceleration_mm_yr2` |
| D35 | `D35_intensification_hotspot_location` | `D35_cell_with_largest_mean_absolute_acceleration` |
| D41 | `D41_temporal_dominant_process` | `D41_dominant_temporal_component` |
| D42 | `D42_temporal_evolution_archetype` | `D42_temporal_behavior_class` |
| S11 | `S11_reference_anchor_profile` | `S11_nearest_representation_cluster` |
| S12 | `S12_reference_anchor_distance` | `S12_distance_to_nearest_representation_cluster` |
| S13 | `S13_reference_anchor_margin` | `S13_assignment_margin` |
| S14 | `S14_reference_assignment_status` | `S14_assignment_clarity` |
| S15 | `S15_reference_anchor_profile_description` | `S15_description_of_representation_cluster` |
| S21 | `S21_local_isolation_score` | `S21_representation_isolation` |
| S22 | `S22_representation_rarity_class` | `S22_representation_isolation_class` |
| S31 | `S31_representation_monitoring_rarity_gap_p` | `S31_gap_between_representation_and_monitoring_rarity` |
| S32 | `S32_representation_monitoring_rarity_relation` | `S32_rarity_gap_class` |
| S33 | `S33_monitoring_distinctive_dimension` | `S33_most_unusual_monitoring_group` |
| S41 | `S41_encoder_perceived_local_structure_strength` | `S41_variability_of_cell_tokens_within_tile` |
| S42 | `S42_encoder_perceived_local_structure_class` | `S42_token_variability_class` |
| S43 | `S43_encoder_perceived_local_structure_concentration` | `S43_concentration_of_token_variability` |
| X11 | `X11_causal_attribution_refusal` | `X11_cause_refusal` |
| X12 | `X12_future_forecast_refusal` | `X12_forecast_refusal` |
| X15 | `X15_intervention_recommendation_refusal` | `X15_intervention_refusal` |
| X21 | `X21_exact_asset_refusal` | `X21_exact_assets_refusal` |
| X22 | `X22_point_subcell_exact_refusal` | `X22_sub_cell_mps_refusal` |
| X23 | `X23_unsupported_displacement_component_refusal` | `X23_other_displacement_components_refusal` |
| X26 | `X26_unsupported_ranking_superlative_refusal` | `X26_open_rankings_refusal` |
| X32 | `X32_representation_causality_refusal` | `X32_representation_as_causal_evidence_refusal` |
| X33 | `X33_model_mechanism_certainty_refusal` | `X33_mechanism_certainty_refusal` |
