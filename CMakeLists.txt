cmake_minimum_required(VERSION 3.20)

project(ControlLibrary VERSION 0.2.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
    include(CTest)
    set(_controllibrary_top_level ON)
else()
    set(_controllibrary_top_level OFF)
endif()
# A static archive is useful in shared desktop targets, but bare-metal linkers
# normally want the application's fixed memory layout rather than a GOT.
if(DEFINED CMAKE_POSITION_INDEPENDENT_CODE)
    set(_controllibrary_default_pic "${CMAKE_POSITION_INDEPENDENT_CODE}")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Generic" OR ESP_PLATFORM)
    set(_controllibrary_default_pic OFF)
else()
    set(_controllibrary_default_pic ON)
endif()
option(CONTROLLIBRARY_POSITION_INDEPENDENT_CODE "Build position-independent library objects"
       ${_controllibrary_default_pic})
option(CONTROLLIBRARY_ENABLE_NLP_PROFILE
       "Compile internal phase timers for the multiple-shooting benchmark" OFF)

set(_controllibrary_default_examples OFF)
set(_controllibrary_tests OFF)
if(_controllibrary_top_level AND (NOT CMAKE_CROSSCOMPILING OR CMAKE_CROSSCOMPILING_EMULATOR))
    set(_controllibrary_default_examples ON)
    set(_controllibrary_tests ${BUILD_TESTING})
endif()
option(CONTROLLIBRARY_BUILD_EXAMPLES "Build ControlLibrary examples"
       ${_controllibrary_default_examples})

find_package(Eigen3 3.4 REQUIRED NO_MODULE)

set(CONTROLLIBRARY_SOURCES
    src/modeling.cpp
    src/frequency_response_design.cpp
    src/frequency_robustness.cpp
    src/differentiation.cpp
    src/differentiable_models.cpp
    src/ode.cpp
    src/boundary_value.cpp
    src/hybrid_simulation.cpp
    src/statistics.cpp
    src/overlapping_allan_variance.cpp
    src/experiment_design.cpp
    src/output_sensitivity.cpp
    src/regression.cpp
    src/square_root_recursive_least_squares.cpp
    src/scalar_set_membership.cpp
    src/page_cusum.cpp
    src/yule_walker.cpp
    src/polynomial_endpoint_filter.cpp
    src/hampel_filter.cpp
    src/scalar_interval_state_estimator.cpp
    src/robust_least_squares.cpp
    src/analysis.cpp
    src/optimal.cpp
    src/estimation.cpp
    src/covariance_intersection.cpp
    src/unscented_kalman_filter.cpp
    src/particle_filter.cpp
    src/moving_horizon_estimation.cpp
    src/optimization.cpp
    src/scalar_optimization.cpp
    src/scalar_root.cpp
    src/nelder_mead.cpp
    src/quadratic_program.cpp
    src/parametric_quadratic_program.cpp
    src/semidefinite_program.cpp
    src/robust_state_feedback.cpp
    src/robust_output_feedback.cpp
    src/nonlinear_program.cpp
    src/controllers.cpp
    src/pid_tuning.cpp
    src/scheduled_state_feedback.cpp
    src/super_twisting.cpp
    src/backstepping.cpp
    src/feedback_linearization.cpp
    src/passivity_damping_injection.cpp
    src/scalar_reference_governor.cpp
    src/smith_delay_predictor.cpp
    src/reference_prefilter.cpp
    src/fixed_gain_compensator.cpp
    src/repetitive_compensator.cpp
    src/paired_extremum_seeking.cpp
    src/gaussian_chance_constraint.cpp
    src/mpc.cpp
    src/explicit_linear_mpc.cpp
    src/tube_linear_mpc.cpp
    src/robotics.cpp
    src/rigid_body_dynamics.cpp
    src/simulation.cpp
    src/discretization.cpp
    src/first_order_hold.cpp
    src/finite_horizon_gramians.cpp
    src/interconnections.cpp
    src/interpolation.cpp
    src/natural_smoothing_spline.cpp
    src/trajectory_optimization.cpp
    src/multiple_shooting.cpp
    src/continuous_nmpc.cpp
    src/scenario_nmpc.cpp
    src/tube_nonlinear_mpc.cpp
    src/iterative_lqr.cpp
    src/arx.cpp
    src/era.cpp
    src/kalman_smoother.cpp
    src/linear_gaussian_noise_em.cpp
    src/krylov.cpp
    src/lyapunov.cpp
    src/sylvester.cpp
    src/model_reduction.cpp
    src/sparse_quadratic_program.cpp
    src/steady_state_target.cpp
    src/tracking_design.cpp
    src/quadrature.cpp
    src/total_least_squares.cpp
    src/pbh_analysis.cpp
    src/fir.cpp
    src/trust_region.cpp
    src/lbfgs.cpp
    src/spectral_projected_gradient.cpp
    src/nonlinear_system_newton.cpp
    src/l1_proximal_gradient.cpp
    src/ransac_regression.cpp
    src/equality_augmented_lagrangian.cpp
    src/equality_constrained_least_squares.cpp
    src/nonnegative_least_squares.cpp
    src/persistent_excitation.cpp
    src/multivariate_whiteness.cpp
    src/parameter_estimability.cpp
    src/d_optimal_measurements.cpp
    src/d_optimal_allocation.cpp
    src/anderson_acceleration.cpp
    src/isotonic_regression.cpp
    src/weighted_total_variation.cpp
    src/capped_simplex_projection.cpp
    src/bounded_least_squares.cpp
    src/group_sparse_least_squares.cpp
    src/variable_projection.cpp
    src/profile_least_squares.cpp
    src/sandwich_covariance.cpp
    src/cluster_sandwich_covariance.cpp
    src/recursive_residual_diagnostics.cpp
    src/leave_group_out_least_squares.cpp
    src/bounded_huber_regression.cpp
    src/gaussian_imputation.cpp
    src/ridge_regularization_path.cpp
    src/linear_quantile_regression.cpp
    src/box_nonlinear_least_squares.cpp
    src/covariance_shrinkage.cpp
    src/orthogonal_matching_pursuit.cpp
    src/snapshot_pod.cpp
    src/a_optimal_measurements.cpp
    src/canonical_correlation.cpp
    src/simpls_regression.cpp
    src/snapshot_dmd.cpp
    src/nonnegative_matrix_factorization.cpp
    src/randomized_svd.cpp
    src/pivoted_cholesky.cpp
    src/frequent_directions.cpp
    src/principal_component_pursuit.cpp
    src/deterministic_subspace_realization.cpp
)

foreach(source IN LISTS CONTROLLIBRARY_SOURCES)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
        message(FATAL_ERROR "Required ControlLibrary source is missing: ${source}")
    endif()
endforeach()

add_library(ControlLibrary STATIC ${CONTROLLIBRARY_SOURCES})
add_library(ControlLibrary::ControlLibrary ALIAS ControlLibrary)
if(MSVC)
    set(_controllibrary_pbc_strict_fp /fp:strict)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    set(_controllibrary_pbc_strict_fp -frounding-math -ffp-contract=off -fno-fast-math)
else()
    set(_controllibrary_pbc_strict_fp)
endif()
# Preserve the passivity evaluator and its FENV tests under strict binary64 semantics.
if(_controllibrary_pbc_strict_fp)
    set_property(SOURCE src/passivity_damping_injection.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
    set_property(SOURCE src/scalar_reference_governor.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
    set_property(SOURCE src/smith_delay_predictor.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
    set_property(SOURCE src/reference_prefilter.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
    set_property(SOURCE src/fixed_gain_compensator.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
    set_property(SOURCE src/scalar_set_membership.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
    set_property(SOURCE src/page_cusum.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
    set_property(SOURCE src/yule_walker.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
    set_property(SOURCE src/polynomial_endpoint_filter.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
    set_property(SOURCE src/hampel_filter.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
    set_property(SOURCE src/overlapping_allan_variance.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
    set_property(SOURCE src/scalar_interval_state_estimator.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
    set_property(SOURCE src/repetitive_compensator.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
    set_property(SOURCE src/paired_extremum_seeking.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
    set_property(SOURCE src/gaussian_chance_constraint.cpp APPEND PROPERTY COMPILE_OPTIONS ${_controllibrary_pbc_strict_fp})
endif()
if(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
    target_compile_definitions(ControlLibrary PRIVATE CONTROLLIBRARY_ENABLE_NLP_PROFILE=1)
endif()
target_compile_features(ControlLibrary PUBLIC cxx_std_17)
# Eigen-heavy translation units can exceed the standard COFF section limit in Debug.
target_compile_options(ControlLibrary PRIVATE $<$<AND:$<CXX_COMPILER_ID:MSVC>,$<CONFIG:Debug>>:/bigobj>)
target_include_directories(ControlLibrary
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(ControlLibrary PUBLIC Eigen3::Eigen)
set_target_properties(ControlLibrary PROPERTIES
    EXPORT_NAME ControlLibrary
    VERSION ${PROJECT_VERSION}
    POSITION_INDEPENDENT_CODE "${CONTROLLIBRARY_POSITION_INDEPENDENT_CODE}"
    CXX_EXTENSIONS OFF
)

# Co-installed configurations must not overwrite one another's static archive.
# Keep the historical Release path; direct consumers can use the exported target.
set(_archive_variant "$<IF:$<BOOL:$<CONFIG>>,$<LOWER_CASE:$<CONFIG>>,noconfig>")
install(TARGETS ControlLibrary EXPORT ControlLibraryTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}$<$<NOT:$<CONFIG:Release>>:/${_archive_variant}>"
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/InstallBinaryInterface.cmake")
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
    message(FATAL_ERROR "Required project license file is missing: LICENSE")
endif()
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/ControlLibrary)
set(CONTROLLIBRARY_EXAMPLES
    pendulum identification particle_filter inverse_kinematics frequency_response_batch
    nonlinear_trajectory robot_drive thermal_identification explicit_and_tube_mpc
    joint_nonlinear_mpc continuous_joint_nmpc nonlinear_tube_speed_control thermal_experiment
    thermal_reduction_smoothing robust_servo_design finite_horizon_gramians square_root_recursive_least_squares total_least_squares covariance_intersection pid_tuning feedback_linearization_consumer scalar_reference_governor_consumer smith_delay_predictor_consumer reference_prefilter_consumer fixed_gain_compensator_consumer scalar_set_membership_consumer page_cusum_consumer repetitive_compensator_consumer yule_walker_consumer paired_extremum_seeking_consumer polynomial_endpoint_filter_consumer hampel_filter_consumer overlapping_allan_variance_consumer scalar_interval_state_estimator_consumer gaussian_chance_constraint_consumer)
foreach(example_name IN LISTS CONTROLLIBRARY_EXAMPLES)
    set(example_source "examples/${example_name}.cpp")
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${example_source}")
        message(FATAL_ERROR "Required ControlLibrary example is missing: ${example_source}")
    endif()
    install(FILES "${example_source}"
        DESTINATION ${CMAKE_INSTALL_DATADIR}/ControlLibrary/examples)
endforeach()
install(FILES README.md CONTRIBUTING.md LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/ControlLibrary)
install(EXPORT ControlLibraryTargets
    FILE ControlLibraryTargets.cmake
    NAMESPACE ControlLibrary::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ControlLibrary
)

configure_package_config_file(
    cmake/ControlLibraryConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/ControlLibraryConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ControlLibrary
    PATH_VARS CMAKE_INSTALL_DATADIR
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/ControlLibraryConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/ControlLibraryConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/ControlLibraryConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ControlLibrary
)

if(_controllibrary_tests)
    # Audit the binary interface installation without configuring a C++ compiler.
    add_test(NAME cmake_binary_install_filter COMMAND "${CMAKE_COMMAND}"
        "-DINSTALL_RULES=${CMAKE_CURRENT_SOURCE_DIR}/cmake/InstallBinaryInterface.cmake"
        "-DBINARY_ROOT=${CMAKE_CURRENT_BINARY_DIR}/cmake-tests"
        "-DGENERATOR=${CMAKE_GENERATOR}"
        "-DGENERATOR_PLATFORM=${CMAKE_GENERATOR_PLATFORM}"
        "-DGENERATOR_TOOLSET=${CMAKE_GENERATOR_TOOLSET}"
        "-DGENERATOR_INSTANCE=${CMAKE_GENERATOR_INSTANCE}"
        "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tests/binary_install_filter.cmake")
    if(NOT CMAKE_CROSSCOMPILING)
        get_property(_cl_multi GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
        add_test(NAME cmake_coinstall COMMAND "${CMAKE_COMMAND}"
            "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
            "-DBINARY_ROOT=${CMAKE_CURRENT_BINARY_DIR}/cmake-tests"
            "-DGENERATOR=${CMAKE_GENERATOR}" "-DMULTI_CONFIG=${_cl_multi}"
            "-DGENERATOR_PLATFORM=${CMAKE_GENERATOR_PLATFORM}"
            "-DGENERATOR_TOOLSET=${CMAKE_GENERATOR_TOOLSET}"
            "-DCXX_COMPILER=${CMAKE_CXX_COMPILER}" "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
            "-DTOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}" "-DEIGEN_DIR=${Eigen3_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tests/coinstall.cmake")
    endif()
    # Exercise add_subdirectory without rebuilding the entire library in a second tree.
    add_test(NAME cmake_subproject COMMAND "${CMAKE_COMMAND}"
        -S "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tests/consumer"
        -B "${CMAKE_CURRENT_BINARY_DIR}/cmake-tests/subproject"
        -G "${CMAKE_GENERATOR}" -A "${CMAKE_GENERATOR_PLATFORM}" -T "${CMAKE_GENERATOR_TOOLSET}"
        "-DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}"
        "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
        "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
        "-DEigen3_DIR=${Eigen3_DIR}"
        "-DCONTROLLIBRARY_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}")

    set(CONTROLLIBRARY_TESTS
        modeling optimal optimization scalar_optimization scalar_root nelder_mead controllers pid_tuning scheduled_state_feedback super_twisting backstepping feedback_linearization passivity_damping_injection passivity_damping_fenv scalar_reference_governor smith_delay_predictor reference_prefilter reference_prefilter_local_budget fixed_gain_compensator repetitive_compensator paired_extremum_seeking gaussian_chance_constraint robotics discretization first_order_hold finite_horizon_gramians interconnections interpolation natural_smoothing_spline
        trajectory_optimization differentiation ode statistics robust_least_squares
        continuous_discrete_ekf rigid_body_dynamics boundary_value experiment_design quadratic_program
        nonlinear_program multiple_shooting continuous_nmpc scenario_nmpc output_sensitivity regression square_root_recursive_least_squares scalar_set_membership page_cusum yule_walker polynomial_endpoint_filter hampel_filter overlapping_allan_variance scalar_interval_state_estimator unscented_kalman_filter
        covariance_intersection particle_filter moving_horizon_estimation parametric_quadratic_program semidefinite_program
        robust_state_feedback robust_output_feedback frequency_response_design frequency_robustness explicit_linear_mpc tube_linear_mpc tube_nonlinear_mpc iterative_lqr hybrid_simulation
        arx era kalman_smoother linear_gaussian_noise_em krylov lyapunov sylvester model_reduction sparse_quadratic_program steady_state_target tracking_design quadrature total_least_squares pbh_analysis fir trust_region lbfgs spectral_projected_gradient nonlinear_system_newton l1_proximal_gradient ransac_regression equality_augmented_lagrangian equality_constrained_least_squares nonnegative_least_squares persistent_excitation multivariate_whiteness parameter_estimability d_optimal_measurements d_optimal_allocation anderson_acceleration isotonic_regression weighted_total_variation capped_simplex_projection bounded_least_squares group_sparse_least_squares variable_projection profile_least_squares sandwich_covariance cluster_sandwich_covariance recursive_residual_diagnostics leave_group_out_least_squares bounded_huber_regression gaussian_imputation ridge_regularization_path linear_quantile_regression box_nonlinear_least_squares covariance_shrinkage orthogonal_matching_pursuit snapshot_pod a_optimal_measurements canonical_correlation simpls_regression snapshot_dmd nonnegative_matrix_factorization randomized_svd pivoted_cholesky frequent_directions principal_component_pursuit deterministic_subspace_realization)
    foreach(test_name IN LISTS CONTROLLIBRARY_TESTS)
        set(test_source "tests/test_${test_name}.cpp")
        if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${test_source}")
            message(FATAL_ERROR "Required ControlLibrary test is missing: ${test_source}")
        endif()
        add_executable(test_${test_name} "${test_source}")
        target_link_libraries(test_${test_name} PRIVATE ControlLibrary::ControlLibrary)
        if(_controllibrary_pbc_strict_fp AND (test_name STREQUAL "passivity_damping_injection" OR test_name STREQUAL "passivity_damping_fenv"))
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "scalar_reference_governor")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "smith_delay_predictor")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "reference_prefilter")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "reference_prefilter_local_budget")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "fixed_gain_compensator")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "scalar_set_membership")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "page_cusum")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "yule_walker")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "polynomial_endpoint_filter")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "hampel_filter")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "overlapping_allan_variance")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "scalar_interval_state_estimator")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "repetitive_compensator")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "paired_extremum_seeking")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        if(_controllibrary_pbc_strict_fp AND test_name STREQUAL "gaussian_chance_constraint")
            target_compile_options(test_${test_name} PRIVATE ${_controllibrary_pbc_strict_fp})
        endif()
        add_test(NAME ${test_name} COMMAND test_${test_name})
    endforeach()
endif()

if(CONTROLLIBRARY_BUILD_EXAMPLES)
    foreach(example_name IN LISTS CONTROLLIBRARY_EXAMPLES)
        set(example_source "examples/${example_name}.cpp")
        add_executable(example_${example_name} "${example_source}")
        target_link_libraries(example_${example_name} PRIVATE ControlLibrary::ControlLibrary)
        if(_controllibrary_tests)
            add_test(NAME example_${example_name} COMMAND example_${example_name})
        endif()
    endforeach()
endif()

# Benchmark targets and CPack configuration belong to the standalone project.
if(NOT _controllibrary_top_level)
    return()
endif()

add_executable(benchmark_prepared_quadratic EXCLUDE_FROM_ALL benchmarks/prepared_quadratic.cpp)
target_link_libraries(benchmark_prepared_quadratic PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_model_numerics EXCLUDE_FROM_ALL benchmarks/model_numerics.cpp)
target_link_libraries(benchmark_model_numerics PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_diagonal_regression EXCLUDE_FROM_ALL benchmarks/diagonal_regression.cpp)
target_link_libraries(benchmark_diagonal_regression PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_least_squares EXCLUDE_FROM_ALL benchmarks/least_squares.cpp)
target_link_libraries(benchmark_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_recursive_least_squares EXCLUDE_FROM_ALL benchmarks/recursive_least_squares.cpp)
target_link_libraries(benchmark_recursive_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_square_root_recursive_least_squares EXCLUDE_FROM_ALL benchmarks/square_root_recursive_least_squares.cpp)
target_link_libraries(benchmark_square_root_recursive_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_total_least_squares EXCLUDE_FROM_ALL benchmarks/total_least_squares.cpp)
target_link_libraries(benchmark_total_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_covariance_intersection EXCLUDE_FROM_ALL benchmarks/covariance_intersection.cpp)
target_link_libraries(benchmark_covariance_intersection PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_nonlinear_system_newton EXCLUDE_FROM_ALL benchmarks/nonlinear_system_newton.cpp)
target_link_libraries(benchmark_nonlinear_system_newton PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_equality_constrained_least_squares EXCLUDE_FROM_ALL benchmarks/equality_constrained_least_squares.cpp)
target_link_libraries(benchmark_equality_constrained_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_nonnegative_least_squares EXCLUDE_FROM_ALL benchmarks/nonnegative_least_squares.cpp)
target_link_libraries(benchmark_nonnegative_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_persistent_excitation EXCLUDE_FROM_ALL benchmarks/persistent_excitation.cpp)
target_link_libraries(benchmark_persistent_excitation PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_multivariate_whiteness EXCLUDE_FROM_ALL benchmarks/multivariate_whiteness.cpp)
target_link_libraries(benchmark_multivariate_whiteness PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_parameter_estimability EXCLUDE_FROM_ALL benchmarks/parameter_estimability.cpp)
target_link_libraries(benchmark_parameter_estimability PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_d_optimal_measurements EXCLUDE_FROM_ALL benchmarks/d_optimal_measurements.cpp)
target_link_libraries(benchmark_d_optimal_measurements PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_d_optimal_allocation EXCLUDE_FROM_ALL benchmarks/d_optimal_allocation.cpp)
target_link_libraries(benchmark_d_optimal_allocation PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_anderson_acceleration EXCLUDE_FROM_ALL benchmarks/anderson_acceleration.cpp)
target_link_libraries(benchmark_anderson_acceleration PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_isotonic_regression EXCLUDE_FROM_ALL benchmarks/isotonic_regression.cpp)
target_link_libraries(benchmark_isotonic_regression PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_capped_simplex_projection EXCLUDE_FROM_ALL benchmarks/capped_simplex_projection.cpp)
target_link_libraries(benchmark_capped_simplex_projection PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_bounded_least_squares EXCLUDE_FROM_ALL benchmarks/bounded_least_squares.cpp)
target_link_libraries(benchmark_bounded_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_group_sparse_least_squares EXCLUDE_FROM_ALL benchmarks/group_sparse_least_squares.cpp)
target_link_libraries(benchmark_group_sparse_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_variable_projection EXCLUDE_FROM_ALL benchmarks/variable_projection.cpp)
target_link_libraries(benchmark_variable_projection PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_profile_least_squares EXCLUDE_FROM_ALL benchmarks/profile_least_squares.cpp)
target_link_libraries(benchmark_profile_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_sandwich_covariance EXCLUDE_FROM_ALL benchmarks/sandwich_covariance.cpp)
target_link_libraries(benchmark_sandwich_covariance PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_recursive_residual_diagnostics EXCLUDE_FROM_ALL benchmarks/recursive_residual_diagnostics.cpp)
target_link_libraries(benchmark_recursive_residual_diagnostics PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_leave_group_out_least_squares EXCLUDE_FROM_ALL benchmarks/leave_group_out_least_squares.cpp)
target_link_libraries(benchmark_leave_group_out_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_bounded_huber_regression EXCLUDE_FROM_ALL benchmarks/bounded_huber_regression.cpp)
target_link_libraries(benchmark_bounded_huber_regression PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_gaussian_imputation EXCLUDE_FROM_ALL benchmarks/gaussian_imputation.cpp)
target_link_libraries(benchmark_gaussian_imputation PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_ridge_regularization_path EXCLUDE_FROM_ALL benchmarks/ridge_regularization_path.cpp)
target_link_libraries(benchmark_ridge_regularization_path PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_linear_quantile_regression EXCLUDE_FROM_ALL benchmarks/linear_quantile_regression.cpp)
target_link_libraries(benchmark_linear_quantile_regression PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_box_nonlinear_least_squares EXCLUDE_FROM_ALL benchmarks/box_nonlinear_least_squares.cpp)
target_link_libraries(benchmark_box_nonlinear_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_covariance_shrinkage EXCLUDE_FROM_ALL benchmarks/covariance_shrinkage.cpp)
target_link_libraries(benchmark_covariance_shrinkage PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_orthogonal_matching_pursuit EXCLUDE_FROM_ALL benchmarks/orthogonal_matching_pursuit.cpp)
target_link_libraries(benchmark_orthogonal_matching_pursuit PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_snapshot_pod EXCLUDE_FROM_ALL benchmarks/snapshot_pod.cpp)
target_link_libraries(benchmark_snapshot_pod PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_a_optimal_measurements EXCLUDE_FROM_ALL benchmarks/a_optimal_measurements.cpp)
target_link_libraries(benchmark_a_optimal_measurements PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_canonical_correlation EXCLUDE_FROM_ALL benchmarks/canonical_correlation.cpp)
target_link_libraries(benchmark_canonical_correlation PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_simpls_regression EXCLUDE_FROM_ALL benchmarks/simpls_regression.cpp)
target_link_libraries(benchmark_simpls_regression PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_snapshot_dmd EXCLUDE_FROM_ALL benchmarks/snapshot_dmd.cpp)
target_link_libraries(benchmark_snapshot_dmd PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_nonnegative_matrix_factorization EXCLUDE_FROM_ALL benchmarks/nonnegative_matrix_factorization.cpp)
target_link_libraries(benchmark_nonnegative_matrix_factorization PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_randomized_svd EXCLUDE_FROM_ALL benchmarks/randomized_svd.cpp)
target_link_libraries(benchmark_randomized_svd PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_pivoted_cholesky EXCLUDE_FROM_ALL benchmarks/pivoted_cholesky.cpp)
target_link_libraries(benchmark_pivoted_cholesky PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_frequent_directions EXCLUDE_FROM_ALL benchmarks/frequent_directions.cpp)
target_link_libraries(benchmark_frequent_directions PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_principal_component_pursuit EXCLUDE_FROM_ALL benchmarks/principal_component_pursuit.cpp)
target_link_libraries(benchmark_principal_component_pursuit PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_deterministic_subspace_realization EXCLUDE_FROM_ALL benchmarks/deterministic_subspace_realization.cpp)
target_link_libraries(benchmark_deterministic_subspace_realization PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_cross_domain_methods EXCLUDE_FROM_ALL benchmarks/cross_domain_methods.cpp)
target_link_libraries(benchmark_cross_domain_methods PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_statistics EXCLUDE_FROM_ALL benchmarks/statistics.cpp)
target_link_libraries(benchmark_statistics PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_finite_horizon_gramians EXCLUDE_FROM_ALL benchmarks/finite_horizon_gramians.cpp)
target_link_libraries(benchmark_finite_horizon_gramians PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_arx_identification EXCLUDE_FROM_ALL benchmarks/arx_identification.cpp)
target_link_libraries(benchmark_arx_identification PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_robust_least_squares EXCLUDE_FROM_ALL
    benchmarks/robust_least_squares.cpp)
target_link_libraries(benchmark_robust_least_squares PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_kalman_prediction EXCLUDE_FROM_ALL benchmarks/kalman_prediction.cpp)
target_link_libraries(benchmark_kalman_prediction PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_welch_frequency_response EXCLUDE_FROM_ALL
    benchmarks/welch_frequency_response.cpp)
target_link_libraries(benchmark_welch_frequency_response PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_multiple_shooting EXCLUDE_FROM_ALL benchmarks/multiple_shooting.cpp)
target_link_libraries(benchmark_multiple_shooting PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_continuous_nmpc EXCLUDE_FROM_ALL benchmarks/continuous_nmpc.cpp)
target_link_libraries(benchmark_continuous_nmpc PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_robust_nmpc EXCLUDE_FROM_ALL benchmarks/robust_nmpc.cpp)
target_link_libraries(benchmark_robust_nmpc PRIVATE ControlLibrary::ControlLibrary)
if(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
    target_include_directories(benchmark_multiple_shooting PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(benchmark_multiple_shooting PRIVATE CONTROLLIBRARY_ENABLE_NLP_PROFILE=1)
endif()
add_executable(benchmark_riccati EXCLUDE_FROM_ALL benchmarks/riccati.cpp)
target_link_libraries(benchmark_riccati PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_kalman_smoother EXCLUDE_FROM_ALL benchmarks/kalman_smoother.cpp)
target_link_libraries(benchmark_kalman_smoother PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_linear_gaussian_noise_em EXCLUDE_FROM_ALL benchmarks/linear_gaussian_noise_em.cpp)
target_link_libraries(benchmark_linear_gaussian_noise_em PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_robotics EXCLUDE_FROM_ALL benchmarks/robotics.cpp)
target_link_libraries(benchmark_robotics PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_quadratic_program_scaling EXCLUDE_FROM_ALL
    benchmarks/quadratic_program_scaling.cpp)
target_link_libraries(benchmark_quadratic_program_scaling PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_sparse_quadratic_program EXCLUDE_FROM_ALL
    benchmarks/sparse_quadratic_program.cpp)
target_link_libraries(benchmark_sparse_quadratic_program PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_semidefinite_program EXCLUDE_FROM_ALL
    benchmarks/semidefinite_program.cpp)
target_link_libraries(benchmark_semidefinite_program PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_parametric_quadratic_program EXCLUDE_FROM_ALL
    benchmarks/parametric_quadratic_program.cpp)
target_link_libraries(benchmark_parametric_quadratic_program PRIVATE
    ControlLibrary::ControlLibrary)
add_executable(benchmark_tube_linear_mpc EXCLUDE_FROM_ALL benchmarks/tube_linear_mpc.cpp)
target_link_libraries(benchmark_tube_linear_mpc PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_robust_state_feedback EXCLUDE_FROM_ALL
    benchmarks/robust_state_feedback.cpp)
target_link_libraries(benchmark_robust_state_feedback PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_robust_control_workflow EXCLUDE_FROM_ALL benchmarks/robust_control_workflow.cpp)
target_link_libraries(benchmark_robust_control_workflow PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_experiment_design EXCLUDE_FROM_ALL benchmarks/experiment_design.cpp)
target_link_libraries(benchmark_experiment_design PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_discretization EXCLUDE_FROM_ALL benchmarks/discretization.cpp)
target_link_libraries(benchmark_discretization PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_implicit_euler EXCLUDE_FROM_ALL benchmarks/implicit_euler.cpp)
target_link_libraries(benchmark_implicit_euler PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_output_sensitivity EXCLUDE_FROM_ALL
    benchmarks/output_sensitivity.cpp)
target_link_libraries(benchmark_output_sensitivity PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_tracking_design EXCLUDE_FROM_ALL benchmarks/tracking_design.cpp)
target_link_libraries(benchmark_tracking_design PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_boundary_value EXCLUDE_FROM_ALL benchmarks/boundary_value.cpp)
target_link_libraries(benchmark_boundary_value PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_hybrid_simulation EXCLUDE_FROM_ALL
    benchmarks/hybrid_simulation.cpp)
target_link_libraries(benchmark_hybrid_simulation PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_steady_state_target EXCLUDE_FROM_ALL
    benchmarks/steady_state_target.cpp)
target_link_libraries(benchmark_steady_state_target PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_model_reduction EXCLUDE_FROM_ALL benchmarks/model_reduction.cpp)
target_link_libraries(benchmark_model_reduction PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_rigid_body_dynamics EXCLUDE_FROM_ALL
    benchmarks/rigid_body_dynamics.cpp)
target_link_libraries(benchmark_rigid_body_dynamics PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_nonlinear_ukf EXCLUDE_FROM_ALL benchmarks/nonlinear_ukf.cpp)
target_link_libraries(benchmark_nonlinear_ukf PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_direct_shooting EXCLUDE_FROM_ALL benchmarks/direct_shooting.cpp)
target_link_libraries(benchmark_direct_shooting PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_iterative_lqr EXCLUDE_FROM_ALL benchmarks/iterative_lqr.cpp)
target_link_libraries(benchmark_iterative_lqr PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_differentiable_models EXCLUDE_FROM_ALL
    benchmarks/differentiable_models.cpp)
target_link_libraries(benchmark_differentiable_models PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_controllers EXCLUDE_FROM_ALL benchmarks/controllers.cpp)
target_link_libraries(benchmark_controllers PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_nonlinear_modeling EXCLUDE_FROM_ALL benchmarks/nonlinear_modeling.cpp)
target_link_libraries(benchmark_nonlinear_modeling PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_analysis EXCLUDE_FROM_ALL benchmarks/analysis.cpp)
target_link_libraries(benchmark_analysis PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_interconnections EXCLUDE_FROM_ALL benchmarks/interconnections.cpp)
target_link_libraries(benchmark_interconnections PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_sampled_simulation EXCLUDE_FROM_ALL benchmarks/sampled_simulation.cpp)
target_link_libraries(benchmark_sampled_simulation PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_krylov EXCLUDE_FROM_ALL benchmarks/krylov.cpp)
target_link_libraries(benchmark_krylov PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_particle_filter EXCLUDE_FROM_ALL benchmarks/particle_filter.cpp)
target_link_libraries(benchmark_particle_filter PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_particle_filter_update EXCLUDE_FROM_ALL
    benchmarks/particle_filter_update.cpp)
target_link_libraries(benchmark_particle_filter_update PRIVATE ControlLibrary::ControlLibrary)
target_compile_definitions(benchmark_particle_filter_update PRIVATE
    CONTROLLIBRARY_HAS_IN_PLACE_PARTICLE_PROPAGATOR=1)
add_executable(benchmark_moving_horizon_estimation EXCLUDE_FROM_ALL
    benchmarks/moving_horizon_estimation.cpp)
target_link_libraries(benchmark_moving_horizon_estimation PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_unscented_kalman_filter EXCLUDE_FROM_ALL
    benchmarks/unscented_kalman_filter.cpp)
target_link_libraries(benchmark_unscented_kalman_filter PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_kalman_correction EXCLUDE_FROM_ALL
    benchmarks/kalman_correction.cpp)
target_link_libraries(benchmark_kalman_correction PRIVATE ControlLibrary::ControlLibrary)
if(NOT CMAKE_CROSSCOMPILING)
    add_executable(reference_ecosystem EXCLUDE_FROM_ALL benchmarks/ecosystem_reference.cpp)
    target_link_libraries(reference_ecosystem PRIVATE ControlLibrary::ControlLibrary)
endif()
set(CPACK_PACKAGE_NAME "ControlLibrary")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_FILE_NAME "ControlLibrary-${PROJECT_VERSION}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
set(CPACK_SOURCE_GENERATOR "TGZ;ZIP")
# CPack's source-ignore regexes match absolute paths: excluding "/build/" can
# silently produce an empty archive for a checkout nested below that directory.
# Package a source-only component; never walk build trees or local dotfiles.
set(_source_component ControlLibrarySources)
install(FILES CMakeLists.txt README.md CONTRIBUTING.md LICENSE .gitattributes
    DESTINATION . COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES .clang-format .gitignore
    DESTINATION . COMPONENT ${_source_component} EXCLUDE_FROM_ALL OPTIONAL)
install(FILES .github/workflows/ci.yml
    DESTINATION .github/workflows COMPONENT ${_source_component} EXCLUDE_FROM_ALL OPTIONAL)
install(FILES docs/performance-method-inventory.csv
    DESTINATION docs COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
# These exact rational-reference scripts are source-distribution tests, not
# general Python runtime content. Keep the source component narrowly allowlisted.
install(FILES tests/isotonic_exact_reference.py
    tests/capped_simplex_exact_reference.py
    tests/bounded_least_squares_exact_reference.py
    tests/deterministic_subspace_exact_reference.py
    tests/d_optimal_allocation_exact_reference.py
    tests/pivoted_cholesky_exact_reference.py
    tests/cluster_covariance_exact_reference.py
    tests/smoothing_spline_exact_reference.py
    DESTINATION tests COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
# Arduino provider recipe is source distribution only: never compile, fetch or install
# it with the desktop binary. Keep this explicit allowlist to exclude generated Eigen trees.
install(FILES
    arduino/eigen/README.md
    arduino/eigen/provider.lock.json
    DESTINATION arduino/eigen COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen/adapter/LICENSE-MIT.txt
    DESTINATION arduino/eigen/adapter COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen/adapter/avr-root-shims/algorithm
    arduino/eigen/adapter/avr-root-shims/cassert
    arduino/eigen/adapter/avr-root-shims/cerrno
    arduino/eigen/adapter/avr-root-shims/cfloat
    arduino/eigen/adapter/avr-root-shims/climits
    arduino/eigen/adapter/avr-root-shims/cmath
    arduino/eigen/adapter/avr-root-shims/complex
    arduino/eigen/adapter/avr-root-shims/cstddef
    arduino/eigen/adapter/avr-root-shims/cstdlib
    arduino/eigen/adapter/avr-root-shims/cstring
    arduino/eigen/adapter/avr-root-shims/functional
    arduino/eigen/adapter/avr-root-shims/limits
    DESTINATION arduino/eigen/adapter/avr-root-shims COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen/adapter/avr/src/control_library/arduino/arduino_eigen.hpp
    DESTINATION arduino/eigen/adapter/avr/src/control_library/arduino COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen/adapter/src/control_library/arduino/arduino_eigen.hpp
    arduino/eigen/adapter/src/control_library/arduino/avr_eigen_std.hpp
    DESTINATION arduino/eigen/adapter/src/control_library/arduino COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen/licenses/COPYING.APACHE
    arduino/eigen/licenses/COPYING.BSD
    arduino/eigen/licenses/COPYING.GPL
    arduino/eigen/licenses/COPYING.LGPL
    arduino/eigen/licenses/COPYING.MINPACK
    arduino/eigen/licenses/COPYING.MPL2
    arduino/eigen/licenses/COPYING.README
    DESTINATION arduino/eigen/licenses COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen/patches/eigen-3.4.1-avr-stock-v4.patch
    DESTINATION arduino/eigen/patches COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen/profiles/avr-stock-fixed/library.properties
    DESTINATION arduino/eigen/profiles/avr-stock-fixed COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen/profiles/avr-stock-fixed/src/ControlLibraryEigen.h
    DESTINATION arduino/eigen/profiles/avr-stock-fixed/src COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen/profiles/modern-pristine/library.properties
    DESTINATION arduino/eigen/profiles/modern-pristine COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen/profiles/modern-pristine/src/ControlLibraryEigen.h
    DESTINATION arduino/eigen/profiles/modern-pristine/src COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    tools/generate_arduino_eigen.py
    tools/test_generate_arduino_eigen.py
    DESTINATION tools COMPONENT ${_source_component} EXCLUDE_FROM_ALL)

# Alternate raw-file-pristine AVR provider and single-ZIP embedded API recipes.
# Source inputs only; no generated ZIPs, installed upstream headers or build outputs.
install(FILES
    arduino/control-library-avr-experimental/control-api.lock.json
    arduino/control-library-avr-experimental/generate.py
    DESTINATION arduino/control-library-avr-experimental COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/README.md
    arduino/control-library-avr-experimental/files/library.properties
    DESTINATION arduino/control-library-avr-experimental/files COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/docs/arduino-eigen-fixed-gramians.md
    arduino/control-library-avr-experimental/files/docs/arduino-eigen-fixed-krylov-rank.md
    arduino/control-library-avr-experimental/files/docs/arduino-eigen-fixed-lqr-step.md
    arduino/control-library-avr-experimental/files/docs/arduino-eigen-fixed-state-space.md
    arduino/control-library-avr-experimental/files/docs/embedded-foundation.md
    arduino/control-library-avr-experimental/files/docs/embedded-portable-v2.md
    DESTINATION arduino/control-library-avr-experimental/files/docs COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/examples/FixedFiniteHorizonGramians/FixedFiniteHorizonGramians.ino
    DESTINATION arduino/control-library-avr-experimental/files/examples/FixedFiniteHorizonGramians COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/examples/FixedKrylovRank/FixedKrylovRank.ino
    DESTINATION arduino/control-library-avr-experimental/files/examples/FixedKrylovRank COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/examples/FixedLqrStep/FixedLqrStep.ino
    DESTINATION arduino/control-library-avr-experimental/files/examples/FixedLqrStep COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/examples/FixedStateSpaceObserver/FixedStateSpaceObserver.ino
    DESTINATION arduino/control-library-avr-experimental/files/examples/FixedStateSpaceObserver COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/examples/HeaterPid/HeaterPid.ino
    DESTINATION arduino/control-library-avr-experimental/files/examples/HeaterPid COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/examples/HysteresisTemperature/HysteresisTemperature.ino
    DESTINATION arduino/control-library-avr-experimental/files/examples/HysteresisTemperature COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/examples/IndependentFixedGramiansSmoke/IndependentFixedGramiansSmoke.ino
    DESTINATION arduino/control-library-avr-experimental/files/examples/IndependentFixedGramiansSmoke COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/examples/IndependentFixedKrylovSmoke/IndependentFixedKrylovSmoke.ino
    DESTINATION arduino/control-library-avr-experimental/files/examples/IndependentFixedKrylovSmoke COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/examples/IndependentFixedStateSpaceSmoke/IndependentFixedStateSpaceSmoke.ino
    DESTINATION arduino/control-library-avr-experimental/files/examples/IndependentFixedStateSpaceSmoke COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/examples/PortableControlSmoke/PortableControlSmoke.ino
    DESTINATION arduino/control-library-avr-experimental/files/examples/PortableControlSmoke COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/examples/PortableV2DoubleSmoke/PortableV2DoubleSmoke.ino
    DESTINATION arduino/control-library-avr-experimental/files/examples/PortableV2DoubleSmoke COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/examples/PortableV2FloatSmoke/PortableV2FloatSmoke.ino
    DESTINATION arduino/control-library-avr-experimental/files/examples/PortableV2FloatSmoke COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/examples/ScalarKalmanTinyCovarianceSmoke/ScalarKalmanTinyCovarianceSmoke.ino
    DESTINATION arduino/control-library-avr-experimental/files/examples/ScalarKalmanTinyCovarianceSmoke COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/examples/ScalarSignalEstimation/ScalarSignalEstimation.ino
    DESTINATION arduino/control-library-avr-experimental/files/examples/ScalarSignalEstimation COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/src/ControlLibrary.h
    arduino/control-library-avr-experimental/files/src/ControlLibraryEigen.h
    arduino/control-library-avr-experimental/files/src/ControlLibraryEmbedded.h
    DESTINATION arduino/control-library-avr-experimental/files/src COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/src/control_library/embedded.hpp
    DESTINATION arduino/control-library-avr-experimental/files/src/control_library COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/src/control_library/arduino/fixed_finite_horizon_gramians.hpp
    arduino/control-library-avr-experimental/files/src/control_library/arduino/fixed_krylov_rank.hpp
    arduino/control-library-avr-experimental/files/src/control_library/arduino/fixed_lqr_step.hpp
    arduino/control-library-avr-experimental/files/src/control_library/arduino/fixed_state_space.hpp
    DESTINATION arduino/control-library-avr-experimental/files/src/control_library/arduino COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library-avr-experimental/files/src/control_library/embedded/blocks.hpp
    arduino/control-library-avr-experimental/files/src/control_library/embedded/controllers.hpp
    arduino/control-library-avr-experimental/files/src/control_library/embedded/core.hpp
    arduino/control-library-avr-experimental/files/src/control_library/embedded/estimators.hpp
    arduino/control-library-avr-experimental/files/src/control_library/embedded/filters.hpp
    DESTINATION arduino/control-library-avr-experimental/files/src/control_library/embedded COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen-avr-experimental/generate.py
    DESTINATION arduino/eigen-avr-experimental COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen-avr-experimental/files/README.md
    arduino/eigen-avr-experimental/files/library.properties
    DESTINATION arduino/eigen-avr-experimental/files COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen-avr-experimental/files/examples/BoundedCoreSmoke/BoundedCoreSmoke.ino
    DESTINATION arduino/eigen-avr-experimental/files/examples/BoundedCoreSmoke COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen-avr-experimental/files/examples/FixedCoreLUSmoke/FixedCoreLUSmoke.ino
    DESTINATION arduino/eigen-avr-experimental/files/examples/FixedCoreLUSmoke COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen-avr-experimental/files/examples/TwoTUProfile/TwoTUProfile.ino
    arduino/eigen-avr-experimental/files/examples/TwoTUProfile/demo.cpp
    arduino/eigen-avr-experimental/files/examples/TwoTUProfile/demo.hpp
    DESTINATION arduino/eigen-avr-experimental/files/examples/TwoTUProfile COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen-avr-experimental/files/src/ControlLibraryEigenPristineAVR.h
    arduino/eigen-avr-experimental/files/src/limits
    DESTINATION arduino/eigen-avr-experimental/files/src COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen-avr-experimental/files/src/control_library/arduino/pristine_external/avr_eigen_external_nested_v2b.hpp
    arduino/eigen-avr-experimental/files/src/control_library/arduino/pristine_external/avr_stdlib_adapter.hpp
    arduino/eigen-avr-experimental/files/src/control_library/arduino/pristine_external/bounded_eigen_storage_v2.hpp
    arduino/eigen-avr-experimental/files/src/control_library/arduino/pristine_external/pristine-config.hpp
    arduino/eigen-avr-experimental/files/src/control_library/arduino/pristine_external/profile_anchor.cpp
    DESTINATION arduino/eigen-avr-experimental/files/src/control_library/arduino/pristine_external COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen-avr-experimental/licenses/ControlLibrary-adapter-MIT.txt
    DESTINATION arduino/eigen-avr-experimental/licenses COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen-avr-experimental/licenses/Eigen/COPYING.APACHE
    arduino/eigen-avr-experimental/licenses/Eigen/COPYING.BSD
    arduino/eigen-avr-experimental/licenses/Eigen/COPYING.GPL
    arduino/eigen-avr-experimental/licenses/Eigen/COPYING.LGPL
    arduino/eigen-avr-experimental/licenses/Eigen/COPYING.MINPACK
    arduino/eigen-avr-experimental/licenses/Eigen/COPYING.MPL2
    arduino/eigen-avr-experimental/licenses/Eigen/COPYING.README
    DESTINATION arduino/eigen-avr-experimental/licenses/Eigen COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/eigen-avr-experimental/locks/avrstl-provider.lock.json
    arduino/eigen-avr-experimental/locks/eigen-provider.lock.json
    arduino/eigen-avr-experimental/locks/package-profile.lock.json
    DESTINATION arduino/eigen-avr-experimental/locks COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    arduino/control-library/README.md
    arduino/control-library/_v3_marker_guard.py
    arduino/control-library/canonical.lock.json
    arduino/control-library/generate.py
    arduino/control-library/plan-v2b-resolver.py
    arduino/control-library/plan.py
    arduino/control-library/planning-proof.json
    arduino/control-library/resolver-v2b-proof.json
    arduino/control-library/validation-matrix.json
    DESTINATION arduino/control-library COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
# The modular handbook is source-distribution documentation only. Include only
# registered chapter sources, exact observed data and its required vector
# figure; never walk generated chapter PDFs, page renders, logs or caches.
install(FILES
    handbook/README.md
    handbook/chapters.json
    handbook/handbook.tex
    DESTINATION handbook COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    handbook/chapters/scalar-root/body.tex
    handbook/chapters/scalar-root/references.bib
    handbook/chapters/scalar-root/standalone.tex
    DESTINATION handbook/chapters/scalar-root COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    handbook/chapters/scalar-root/figures/scalar-root-trace.pdf
    DESTINATION handbook/chapters/scalar-root/figures COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    handbook/examples/scalar-root/CMakeLists.txt
    handbook/examples/scalar-root/README.md
    handbook/examples/scalar-root/analytical-reference.csv
    handbook/examples/scalar-root/analytical-reference.json
    handbook/examples/scalar-root/example.cpp
    handbook/examples/scalar-root/observed-terminal.csv
    handbook/examples/scalar-root/observed-trace.csv
    handbook/examples/scalar-root/plot_trace.py
    DESTINATION handbook/examples/scalar-root COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    handbook/shared/macros.tex
    handbook/shared/preamble.tex
    DESTINATION handbook/shared COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    handbook/verification/scalar-root-actual.json
    handbook/verification/scalar-root.json
    DESTINATION handbook/verification COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    handbook/chapters/arduino-embedded-profile/body.tex
    handbook/chapters/arduino-embedded-profile/refs.bib
    handbook/chapters/arduino-embedded-profile/standalone.tex
    DESTINATION handbook/chapters/arduino-embedded-profile COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    handbook/chapters/page-cusum/analytical-reference.csv
    handbook/chapters/page-cusum/body.tex
    handbook/chapters/page-cusum/calibration-analytic-enumeration.csv
    handbook/chapters/page-cusum/references.bib
    handbook/chapters/page-cusum/standalone.tex
    DESTINATION handbook/chapters/page-cusum COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    handbook/chapters/yule-walker/body.tex
    handbook/chapters/yule-walker/references.bib
    handbook/chapters/yule-walker/standalone.tex
    DESTINATION handbook/chapters/yule-walker COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    handbook/examples/page-cusum/inline-example.cpp
    DESTINATION handbook/examples/page-cusum COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    handbook/examples/yule-walker/README.md
    handbook/examples/yule-walker/analytic-reference.csv
    handbook/examples/yule-walker/example.cpp
    DESTINATION handbook/examples/yule-walker COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    handbook/shared/embedded-method-primary-refs.bib
    DESTINATION handbook/shared COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES
    handbook/verification/arduino-embedded-profile.json
    handbook/verification/page-cusum-focused-inline-native.json
    handbook/verification/page-cusum.json
    handbook/verification/yule-walker-focused-native.json
    handbook/verification/yule-walker.json
    DESTINATION handbook/verification COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(DIRECTORY src include tests examples benchmarks cmake docs
    DESTINATION . COMPONENT ${_source_component} EXCLUDE_FROM_ALL
    FILES_MATCHING PATTERN "*.cpp" PATTERN "*.hpp" PATTERN "*.md"
    PATTERN "CMakeLists.txt" PATTERN "*.cmake" PATTERN "*.cmake.in"
    PATTERN "Doxyfile.in" PATTERN "*.dox"
    PATTERN "*.ino" PATTERN "*.ld" PATTERN "*.S" PATTERN "*.c" PATTERN "*.h"
    PATTERN "sdkconfig.defaults" PATTERN "ecosystem_reference.py"
    PATTERN "compare_multiple_shooting.ps1" PATTERN "compare_implicit_euler.ps1"
    PATTERN "compare_dormand_prince.py" PATTERN "compare_diagonal_regression.py"
    PATTERN "compare_recursive_least_squares.py" PATTERN "compare_robotics_ik.py"
    PATTERN "compare_forward_dynamics.py"
    PATTERN ".*" EXCLUDE PATTERN "AGENTS.md" EXCLUDE PATTERN "build" EXCLUDE
    PATTERN "_build" EXCLUDE PATTERN "cmake-build-*" EXCLUDE
    PATTERN "_CPack_Packages" EXCLUDE)
set(CPACK_SOURCE_INSTALLED_DIRECTORIES "")
set(CPACK_SOURCE_INSTALL_CMAKE_PROJECTS "${CMAKE_CURRENT_BINARY_DIR};${PROJECT_NAME};${_source_component};/")
set(CPACK_VERBATIM_VARIABLES ON)

set(CPACK_GENERATOR "TGZ;ZIP")
include(CPack)

if(_controllibrary_tests)
    add_test(NAME cmake_source_package COMMAND "${CMAKE_COMMAND}"
        "-DCPACK_CONFIG=${CPACK_SOURCE_OUTPUT_CONFIG_FILE}"
        "-DARCHIVE_NAME=${CPACK_SOURCE_PACKAGE_FILE_NAME}"
        "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}/cmake-tests/source-package"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tests/source_package.cmake")
endif()

# Run the Generic configuration regression on generators supporting an
# arbitrary CMake target system without requiring an MCU SDK.
# MSVC cannot archive for Generic (it needs the Windows platform rules).
if(_controllibrary_tests AND NOT CMAKE_CROSSCOMPILING AND NOT MSVC AND
   CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
    add_test(NAME cmake_cross_defaults COMMAND "${CMAKE_COMMAND}"
        "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
        "-DBINARY_ROOT=${CMAKE_CURRENT_BINARY_DIR}/cmake-tests"
        "-DGENERATOR=${CMAKE_GENERATOR}"
        "-DCXX=${CMAKE_CXX_COMPILER}"
        "-DMAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
        "-DEIGEN_DIR=${Eigen3_DIR}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tests/cross_defaults.cmake")
endif()
