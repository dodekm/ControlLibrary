cmake_minimum_required(VERSION 3.20)
project(ControlLibraryConsumer VERSION 1.0 LANGUAGES CXX)
enable_testing()
option(CONTROLLIBRARY_VERIFY_ALL_INSTALLED_EXAMPLES
    "Verify the complete installed example inventory and build each example" OFF)

if(CONTROLLIBRARY_SOURCE)
    if(CONTROLLIBRARY_VERIFY_ALL_INSTALLED_EXAMPLES)
        message(FATAL_ERROR "Complete installed-example verification requires find_package mode")
    endif()
    # A parent can own its own test, benchmark and packaging targets.
    set(BUILD_TESTING ON)
    add_custom_target(test_modeling)
    add_custom_target(benchmark_model_numerics)
    include(CPack)
    file(SHA256 "${CPACK_OUTPUT_CONFIG_FILE}" parent_config)
    add_subdirectory("${CONTROLLIBRARY_SOURCE}" library)
    file(SHA256 "${CPACK_OUTPUT_CONFIG_FILE}" current_config)
    if(NOT current_config STREQUAL parent_config)
        message(FATAL_ERROR "ControlLibrary replaced the parent CPack configuration")
    endif()
    set(example_dir "${CONTROLLIBRARY_SOURCE}/examples")
else()
    find_package(ControlLibrary CONFIG REQUIRED)
    set(example_dir "${ControlLibrary_EXAMPLE_DIR}")
endif()

if(CONTROLLIBRARY_VERIFY_ALL_INSTALLED_EXAMPLES)
    # This project is invoked from the source distribution but exclusively
    # links the relocated installed target. Compare the full top-level
    # example inventory, rather than silently accepting missing examples.
    get_filename_component(source_examples "${CMAKE_CURRENT_LIST_DIR}/../../../examples" ABSOLUTE)
    file(GLOB expected_examples LIST_DIRECTORIES false RELATIVE "${source_examples}" "${source_examples}/*.cpp")
    file(GLOB actual_examples LIST_DIRECTORIES false RELATIVE "${example_dir}" "${example_dir}/*.cpp")
    list(SORT expected_examples)
    list(SORT actual_examples)
    if(NOT expected_examples OR NOT "${expected_examples}" STREQUAL "${actual_examples}")
        message(FATAL_ERROR
            "Installed example inventory does not match the repository: expected [${expected_examples}], found [${actual_examples}]")
    endif()
    foreach(example IN LISTS expected_examples)
        if(example STREQUAL "pendulum.cpp")
            continue() # the canonical consumer_pendulum test below covers this example
        endif()
        get_filename_component(name "${example}" NAME_WE)
        add_executable(installed_example_${name} "${example_dir}/${example}")
        target_link_libraries(installed_example_${name} PRIVATE ControlLibrary::ControlLibrary)
        add_test(NAME installed_example_${name} COMMAND installed_example_${name})
    endforeach()
endif()

add_executable(consumer "${example_dir}/pendulum.cpp")
target_link_libraries(consumer PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_pendulum COMMAND consumer)

add_executable(consumer_parameter_estimability "${CMAKE_CURRENT_LIST_DIR}/parameter_estimability.cpp")
target_link_libraries(consumer_parameter_estimability PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_parameter_estimability COMMAND consumer_parameter_estimability)

add_executable(consumer_d_optimal_measurements "${CMAKE_CURRENT_LIST_DIR}/d_optimal_measurements.cpp")
target_link_libraries(consumer_d_optimal_measurements PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_d_optimal_measurements COMMAND consumer_d_optimal_measurements)

add_executable(consumer_d_optimal_allocation "${CMAKE_CURRENT_LIST_DIR}/d_optimal_allocation.cpp")
target_link_libraries(consumer_d_optimal_allocation PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_d_optimal_allocation COMMAND consumer_d_optimal_allocation)

add_executable(consumer_anderson_acceleration "${CMAKE_CURRENT_LIST_DIR}/anderson_acceleration.cpp")
target_link_libraries(consumer_anderson_acceleration PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_anderson_acceleration COMMAND consumer_anderson_acceleration)

add_executable(consumer_isotonic_regression "${CMAKE_CURRENT_LIST_DIR}/isotonic_regression.cpp")
target_link_libraries(consumer_isotonic_regression PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_isotonic_regression COMMAND consumer_isotonic_regression)

add_executable(consumer_weighted_total_variation "${CMAKE_CURRENT_LIST_DIR}/weighted_total_variation.cpp")
target_link_libraries(consumer_weighted_total_variation PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_weighted_total_variation COMMAND consumer_weighted_total_variation)

add_executable(consumer_natural_smoothing_spline "${CMAKE_CURRENT_LIST_DIR}/natural_smoothing_spline.cpp")
target_link_libraries(consumer_natural_smoothing_spline PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_natural_smoothing_spline COMMAND consumer_natural_smoothing_spline)

add_executable(consumer_capped_simplex_projection "${CMAKE_CURRENT_LIST_DIR}/capped_simplex_projection.cpp")
target_link_libraries(consumer_capped_simplex_projection PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_capped_simplex_projection COMMAND consumer_capped_simplex_projection)

add_executable(consumer_bounded_least_squares "${CMAKE_CURRENT_LIST_DIR}/bounded_least_squares.cpp")
target_link_libraries(consumer_bounded_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_bounded_least_squares COMMAND consumer_bounded_least_squares)

add_executable(consumer_group_sparse_least_squares "${CMAKE_CURRENT_LIST_DIR}/group_sparse_least_squares.cpp")
target_link_libraries(consumer_group_sparse_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_group_sparse_least_squares COMMAND consumer_group_sparse_least_squares)

add_executable(consumer_variable_projection "${CMAKE_CURRENT_LIST_DIR}/variable_projection.cpp")
target_link_libraries(consumer_variable_projection PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_variable_projection COMMAND consumer_variable_projection)

add_executable(consumer_profile_least_squares "${CMAKE_CURRENT_LIST_DIR}/profile_least_squares.cpp")
target_link_libraries(consumer_profile_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_profile_least_squares COMMAND consumer_profile_least_squares)

add_executable(consumer_sandwich_covariance "${CMAKE_CURRENT_LIST_DIR}/sandwich_covariance.cpp")
target_link_libraries(consumer_sandwich_covariance PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_sandwich_covariance COMMAND consumer_sandwich_covariance)

add_executable(consumer_cluster_sandwich_covariance "${CMAKE_CURRENT_LIST_DIR}/cluster_sandwich_covariance.cpp")
target_link_libraries(consumer_cluster_sandwich_covariance PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_cluster_sandwich_covariance COMMAND consumer_cluster_sandwich_covariance)

add_executable(consumer_recursive_residual_diagnostics "${CMAKE_CURRENT_LIST_DIR}/recursive_residual_diagnostics.cpp")
target_link_libraries(consumer_recursive_residual_diagnostics PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_recursive_residual_diagnostics COMMAND consumer_recursive_residual_diagnostics)

add_executable(consumer_leave_group_out_least_squares "${CMAKE_CURRENT_LIST_DIR}/leave_group_out_least_squares.cpp")
target_link_libraries(consumer_leave_group_out_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_leave_group_out_least_squares COMMAND consumer_leave_group_out_least_squares)

add_executable(consumer_bounded_huber_regression "${CMAKE_CURRENT_LIST_DIR}/bounded_huber_regression.cpp")
target_link_libraries(consumer_bounded_huber_regression PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_bounded_huber_regression COMMAND consumer_bounded_huber_regression)

add_executable(consumer_gaussian_imputation "${CMAKE_CURRENT_LIST_DIR}/gaussian_imputation.cpp")
target_link_libraries(consumer_gaussian_imputation PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_gaussian_imputation COMMAND consumer_gaussian_imputation)

add_executable(consumer_ridge_regularization_path "${CMAKE_CURRENT_LIST_DIR}/ridge_regularization_path.cpp")
target_link_libraries(consumer_ridge_regularization_path PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_ridge_regularization_path COMMAND consumer_ridge_regularization_path)

add_executable(consumer_linear_quantile_regression "${CMAKE_CURRENT_LIST_DIR}/linear_quantile_regression.cpp")
target_link_libraries(consumer_linear_quantile_regression PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_linear_quantile_regression COMMAND consumer_linear_quantile_regression)

add_executable(consumer_box_nonlinear_least_squares "${CMAKE_CURRENT_LIST_DIR}/box_nonlinear_least_squares.cpp")
target_link_libraries(consumer_box_nonlinear_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_box_nonlinear_least_squares COMMAND consumer_box_nonlinear_least_squares)

add_executable(consumer_covariance_shrinkage "${CMAKE_CURRENT_LIST_DIR}/covariance_shrinkage.cpp")
target_link_libraries(consumer_covariance_shrinkage PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_covariance_shrinkage COMMAND consumer_covariance_shrinkage)

add_executable(consumer_orthogonal_matching_pursuit "${CMAKE_CURRENT_LIST_DIR}/orthogonal_matching_pursuit.cpp")
target_link_libraries(consumer_orthogonal_matching_pursuit PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_orthogonal_matching_pursuit COMMAND consumer_orthogonal_matching_pursuit)

add_executable(consumer_snapshot_pod "${CMAKE_CURRENT_LIST_DIR}/snapshot_pod.cpp")
target_link_libraries(consumer_snapshot_pod PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_snapshot_pod COMMAND consumer_snapshot_pod)

add_executable(consumer_a_optimal_measurements "${CMAKE_CURRENT_LIST_DIR}/a_optimal_measurements.cpp")
target_link_libraries(consumer_a_optimal_measurements PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_a_optimal_measurements COMMAND consumer_a_optimal_measurements)

add_executable(consumer_canonical_correlation "${CMAKE_CURRENT_LIST_DIR}/canonical_correlation.cpp")
target_link_libraries(consumer_canonical_correlation PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_canonical_correlation COMMAND consumer_canonical_correlation)

add_executable(consumer_simpls_regression "${CMAKE_CURRENT_LIST_DIR}/simpls_regression.cpp")
target_link_libraries(consumer_simpls_regression PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_simpls_regression COMMAND consumer_simpls_regression)

add_executable(consumer_snapshot_dmd "${CMAKE_CURRENT_LIST_DIR}/snapshot_dmd.cpp")
target_link_libraries(consumer_snapshot_dmd PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_snapshot_dmd COMMAND consumer_snapshot_dmd)

add_executable(consumer_nonnegative_matrix_factorization "${CMAKE_CURRENT_LIST_DIR}/nonnegative_matrix_factorization.cpp")
target_link_libraries(consumer_nonnegative_matrix_factorization PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_nonnegative_matrix_factorization COMMAND consumer_nonnegative_matrix_factorization)

add_executable(consumer_randomized_svd "${CMAKE_CURRENT_LIST_DIR}/randomized_svd.cpp")
target_link_libraries(consumer_randomized_svd PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_randomized_svd COMMAND consumer_randomized_svd)

add_executable(consumer_pivoted_cholesky "${CMAKE_CURRENT_LIST_DIR}/pivoted_cholesky.cpp")
target_link_libraries(consumer_pivoted_cholesky PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_pivoted_cholesky COMMAND consumer_pivoted_cholesky)

add_executable(consumer_frequent_directions "${CMAKE_CURRENT_LIST_DIR}/frequent_directions.cpp")
target_link_libraries(consumer_frequent_directions PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_frequent_directions COMMAND consumer_frequent_directions)

add_executable(consumer_principal_component_pursuit "${CMAKE_CURRENT_LIST_DIR}/principal_component_pursuit.cpp")
target_link_libraries(consumer_principal_component_pursuit PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_principal_component_pursuit COMMAND consumer_principal_component_pursuit)

add_executable(consumer_linear_gaussian_noise_em "${CMAKE_CURRENT_LIST_DIR}/linear_gaussian_noise_em.cpp")
target_link_libraries(consumer_linear_gaussian_noise_em PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_linear_gaussian_noise_em COMMAND consumer_linear_gaussian_noise_em)

add_executable(consumer_deterministic_subspace_realization "${CMAKE_CURRENT_LIST_DIR}/deterministic_subspace_realization.cpp")
target_link_libraries(consumer_deterministic_subspace_realization PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_deterministic_subspace_realization COMMAND consumer_deterministic_subspace_realization)

add_executable(consumer_pid_tuning "${CMAKE_CURRENT_LIST_DIR}/pid_tuning.cpp")
target_link_libraries(consumer_pid_tuning PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_pid_tuning COMMAND consumer_pid_tuning)

add_executable(consumer_scheduled_state_feedback "${CMAKE_CURRENT_LIST_DIR}/scheduled_state_feedback.cpp")
target_link_libraries(consumer_scheduled_state_feedback PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_scheduled_state_feedback COMMAND consumer_scheduled_state_feedback)

add_executable(consumer_super_twisting "${CMAKE_CURRENT_LIST_DIR}/super_twisting.cpp")
target_link_libraries(consumer_super_twisting PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_super_twisting COMMAND consumer_super_twisting)

add_executable(consumer_backstepping "${CMAKE_CURRENT_LIST_DIR}/backstepping.cpp")
target_link_libraries(consumer_backstepping PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_backstepping COMMAND consumer_backstepping)

add_executable(consumer_feedback_linearization "${CMAKE_CURRENT_LIST_DIR}/feedback_linearization.cpp")
target_link_libraries(consumer_feedback_linearization PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_feedback_linearization COMMAND consumer_feedback_linearization)

add_executable(consumer_passivity_damping_injection "${CMAKE_CURRENT_LIST_DIR}/passivity_damping_injection.cpp")
target_link_libraries(consumer_passivity_damping_injection PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_passivity_damping_injection COMMAND consumer_passivity_damping_injection)

add_executable(consumer_scalar_reference_governor "${CMAKE_CURRENT_LIST_DIR}/scalar_reference_governor.cpp")
target_link_libraries(consumer_scalar_reference_governor PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_scalar_reference_governor COMMAND consumer_scalar_reference_governor)

add_executable(consumer_smith_delay_predictor "${CMAKE_CURRENT_LIST_DIR}/smith_delay_predictor.cpp")
target_link_libraries(consumer_smith_delay_predictor PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_smith_delay_predictor COMMAND consumer_smith_delay_predictor)

add_executable(consumer_reference_prefilter "${CMAKE_CURRENT_LIST_DIR}/reference_prefilter.cpp")
target_link_libraries(consumer_reference_prefilter PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_reference_prefilter COMMAND consumer_reference_prefilter)

add_executable(consumer_fixed_gain_compensator "${CMAKE_CURRENT_LIST_DIR}/fixed_gain_compensator.cpp")
target_link_libraries(consumer_fixed_gain_compensator PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_fixed_gain_compensator COMMAND consumer_fixed_gain_compensator)

add_executable(consumer_scalar_set_membership "${CMAKE_CURRENT_LIST_DIR}/scalar_set_membership.cpp")
target_link_libraries(consumer_scalar_set_membership PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_scalar_set_membership COMMAND consumer_scalar_set_membership)

add_executable(consumer_page_cusum "${CMAKE_CURRENT_LIST_DIR}/page_cusum.cpp")
target_link_libraries(consumer_page_cusum PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_page_cusum COMMAND consumer_page_cusum)

add_executable(consumer_repetitive_compensator "${CMAKE_CURRENT_LIST_DIR}/repetitive_compensator.cpp")
target_link_libraries(consumer_repetitive_compensator PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_repetitive_compensator COMMAND consumer_repetitive_compensator)

add_executable(consumer_yule_walker "${CMAKE_CURRENT_LIST_DIR}/yule_walker.cpp")
target_link_libraries(consumer_yule_walker PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_yule_walker COMMAND consumer_yule_walker)

add_executable(consumer_paired_extremum_seeking "${CMAKE_CURRENT_LIST_DIR}/paired_extremum_seeking.cpp")
target_link_libraries(consumer_paired_extremum_seeking PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_paired_extremum_seeking COMMAND consumer_paired_extremum_seeking)

add_executable(consumer_gaussian_chance_constraint "${CMAKE_CURRENT_LIST_DIR}/gaussian_chance_constraint.cpp")
target_link_libraries(consumer_gaussian_chance_constraint PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_gaussian_chance_constraint COMMAND consumer_gaussian_chance_constraint)

add_executable(consumer_polynomial_endpoint_filter "${CMAKE_CURRENT_LIST_DIR}/polynomial_endpoint_filter.cpp")
target_link_libraries(consumer_polynomial_endpoint_filter PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_polynomial_endpoint_filter COMMAND consumer_polynomial_endpoint_filter)

add_executable(consumer_hampel_filter "${CMAKE_CURRENT_LIST_DIR}/hampel_filter.cpp")
target_link_libraries(consumer_hampel_filter PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_hampel_filter COMMAND consumer_hampel_filter)

add_executable(consumer_overlapping_allan_variance "${CMAKE_CURRENT_LIST_DIR}/overlapping_allan_variance.cpp")
target_link_libraries(consumer_overlapping_allan_variance PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_overlapping_allan_variance COMMAND consumer_overlapping_allan_variance)

add_executable(consumer_scalar_interval_state_estimator "${CMAKE_CURRENT_LIST_DIR}/scalar_interval_state_estimator.cpp")
target_link_libraries(consumer_scalar_interval_state_estimator PRIVATE ControlLibrary::ControlLibrary)
add_test(NAME consumer_scalar_interval_state_estimator COMMAND consumer_scalar_interval_state_estimator)
