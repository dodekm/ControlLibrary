cmake_minimum_required(VERSION 3.20)

# CPack can report success for a valid but empty ZIP. Check the actual archive,
# including the inputs needed to configure its default build and its tests.
execute_process(COMMAND "${CMAKE_CPACK_COMMAND}" --config "${CPACK_CONFIG}" -G ZIP -B "${OUTPUT_DIR}"
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" -E tar tf "${OUTPUT_DIR}/${ARCHIVE_NAME}.zip"
    OUTPUT_VARIABLE contents COMMAND_ERROR_IS_FATAL ANY)
# CPack emits a path listing. Reject ambiguous duplicate/case-alias members
# and unsafe names before comparing membership or extracting selected files.
# Only normal CRLF line separators are normalized; paths themselves are not.
string(REPLACE "\r\n" "\n" contents "${contents}")
string(FIND "${contents}" ";" archive_semicolon)
string(FIND "${contents}" "\r" archive_cr)
# CMake lists also interpret bracket nesting and escaped delimiters.
string(FIND "${contents}" "[" archive_left_bracket)
string(FIND "${contents}" "]" archive_right_bracket)
string(ASCII 92 archive_backslash_character)
string(FIND "${contents}" "${archive_backslash_character}" archive_listing_backslash)
if(NOT archive_semicolon EQUAL -1 OR NOT archive_cr EQUAL -1 OR
   NOT archive_left_bracket EQUAL -1 OR NOT archive_right_bracket EQUAL -1 OR
   NOT archive_listing_backslash EQUAL -1)
    message(FATAL_ERROR "Unsupported delimiter/control character in source archive listing")
endif()
if(NOT ARCHIVE_NAME MATCHES "^[A-Za-z0-9_.-]+$")
    message(FATAL_ERROR "Unexpected source archive root name")
endif()
string(REPLACE "\n" ";" entries "${contents}")
set(archive_seen_folded)
foreach(entry IN LISTS entries)
    if(entry STREQUAL "")
        continue()
    endif()
    string(FIND "${entry}" "\\" archive_backslash)
    if(NOT archive_backslash EQUAL -1 OR entry MATCHES "^/|:|//|(^|/)[^/]*[. ](/|$)")
        message(FATAL_ERROR "Unsafe source archive path: ${entry}")
    endif()
    string(REGEX REPLACE "/$" "" archive_canonical "${entry}")
    string(FIND "${archive_canonical}" "${ARCHIVE_NAME}/" archive_prefix_at)
    if(NOT archive_canonical STREQUAL "${ARCHIVE_NAME}" AND NOT archive_prefix_at EQUAL 0)
        message(FATAL_ERROR "Source archive member outside expected root: ${entry}")
    endif()
    string(TOLOWER "${archive_canonical}" archive_folded)
    if(archive_folded IN_LIST archive_seen_folded)
        message(FATAL_ERROR "Duplicate/case-alias source archive member: ${entry}")
    endif()
    list(APPEND archive_seen_folded "${archive_folded}")
endforeach()
foreach(required IN ITEMS CMakeLists.txt LICENSE .gitattributes cmake/ControlLibraryConfig.cmake.in
        cmake/documentation/CMakeLists.txt cmake/documentation/Doxyfile.in
        cmake/documentation/VerifyReference.cmake
        docs/reference/index.md docs/reference/modules.dox docs/reference/examples.dox
        cmake/tests/source_package.cmake cmake/tests/cross_defaults.cmake cmake/tests/coinstall.cmake
        cmake/tests/consumer/CMakeLists.txt
        cmake/InstallBinaryInterface.cmake cmake/tests/binary_install_filter.cmake
        cmake/toolchains/stm32-m4f.cmake cmake/toolchains/esp32-gcc.cmake
        cmake/tests/stm32/CMakeLists.txt cmake/tests/stm32/smoke.cpp
        cmake/tests/esp32_link/link.cmake cmake/tests/esp32_link/smoke.cpp
        docs/stm32.md docs/esp32.md include/control_library/control_library.hpp
        src/scalar_optimization.cpp include/control_library/scalar_optimization.hpp tests/test_scalar_optimization.cpp docs/scalar-optimization.md
        src/nelder_mead.cpp include/control_library/nelder_mead.hpp tests/test_nelder_mead.cpp docs/nelder-mead.md
        src/pid_tuning.cpp include/control_library/pid_tuning.hpp tests/test_pid_tuning.cpp
        docs/pid-tuning.md examples/pid_tuning.cpp cmake/tests/consumer/pid_tuning.cpp
        src/scheduled_state_feedback.cpp include/control_library/scheduled_state_feedback.hpp
        tests/test_scheduled_state_feedback.cpp docs/scheduled-state-feedback.md cmake/tests/consumer/scheduled_state_feedback.cpp
        src/super_twisting.cpp include/control_library/super_twisting.hpp
        tests/test_super_twisting.cpp docs/super-twisting.md cmake/tests/consumer/super_twisting.cpp
        src/backstepping.cpp include/control_library/backstepping.hpp
        tests/test_backstepping.cpp docs/backstepping.md cmake/tests/consumer/backstepping.cpp
        src/feedback_linearization.cpp include/control_library/feedback_linearization.hpp
        tests/test_feedback_linearization.cpp docs/feedback-linearization.md examples/feedback_linearization_consumer.cpp cmake/tests/consumer/feedback_linearization.cpp
        src/passivity_damping_injection.cpp include/control_library/passivity_damping_injection.hpp
        tests/test_passivity_damping_injection.cpp tests/passivity_damping_reference.hpp tests/test_passivity_damping_fenv.cpp
        docs/passivity-damping-injection.md cmake/tests/consumer/passivity_damping_injection.cpp
        src/scalar_reference_governor.cpp include/control_library/scalar_reference_governor.hpp
        tests/test_scalar_reference_governor.cpp docs/scalar-reference-governor.md examples/scalar_reference_governor_consumer.cpp cmake/tests/consumer/scalar_reference_governor.cpp
        src/smith_delay_predictor.cpp include/control_library/smith_delay_predictor.hpp
        tests/test_smith_delay_predictor.cpp docs/smith-delay-predictor.md examples/smith_delay_predictor_consumer.cpp cmake/tests/consumer/smith_delay_predictor.cpp
        src/reference_prefilter.cpp include/control_library/reference_prefilter.hpp
        tests/test_reference_prefilter.cpp docs/reference-prefilter.md examples/reference_prefilter_consumer.cpp cmake/tests/consumer/reference_prefilter.cpp
        tests/test_reference_prefilter_local_budget.cpp
        src/fixed_gain_compensator.cpp include/control_library/fixed_gain_compensator.hpp
        tests/test_fixed_gain_compensator.cpp docs/fixed-gain-compensator.md examples/fixed_gain_compensator_consumer.cpp cmake/tests/consumer/fixed_gain_compensator.cpp
        src/scalar_set_membership.cpp include/control_library/scalar_set_membership.hpp
        tests/test_scalar_set_membership.cpp docs/scalar-set-membership.md examples/scalar_set_membership_consumer.cpp cmake/tests/consumer/scalar_set_membership.cpp
        src/page_cusum.cpp include/control_library/page_cusum.hpp
        tests/test_page_cusum.cpp docs/page-cusum.md examples/page_cusum_consumer.cpp cmake/tests/consumer/page_cusum.cpp
        src/yule_walker.cpp include/control_library/yule_walker.hpp
        tests/test_yule_walker.cpp docs/yule-walker.md examples/yule_walker_consumer.cpp cmake/tests/consumer/yule_walker.cpp
        src/polynomial_endpoint_filter.cpp include/control_library/polynomial_endpoint_filter.hpp
        tests/test_polynomial_endpoint_filter.cpp docs/polynomial-endpoint-filter.md examples/polynomial_endpoint_filter_consumer.cpp cmake/tests/consumer/polynomial_endpoint_filter.cpp
        src/hampel_filter.cpp include/control_library/hampel_filter.hpp
        tests/test_hampel_filter.cpp docs/hampel-filter.md examples/hampel_filter_consumer.cpp cmake/tests/consumer/hampel_filter.cpp
        src/overlapping_allan_variance.cpp include/control_library/overlapping_allan_variance.hpp
        tests/test_overlapping_allan_variance.cpp docs/overlapping-allan-variance.md examples/overlapping_allan_variance_consumer.cpp cmake/tests/consumer/overlapping_allan_variance.cpp
        src/scalar_interval_state_estimator.cpp include/control_library/scalar_interval_state_estimator.hpp
        tests/test_scalar_interval_state_estimator.cpp docs/scalar-interval-state-estimator.md examples/scalar_interval_state_estimator_consumer.cpp cmake/tests/consumer/scalar_interval_state_estimator.cpp
        src/repetitive_compensator.cpp include/control_library/repetitive_compensator.hpp
        tests/test_repetitive_compensator.cpp docs/repetitive-compensator.md examples/repetitive_compensator_consumer.cpp cmake/tests/consumer/repetitive_compensator.cpp
        src/paired_extremum_seeking.cpp include/control_library/paired_extremum_seeking.hpp
        tests/test_paired_extremum_seeking.cpp docs/paired-extremum-seeking.md examples/paired_extremum_seeking_consumer.cpp cmake/tests/consumer/paired_extremum_seeking.cpp
        src/gaussian_chance_constraint.cpp include/control_library/gaussian_chance_constraint.hpp
        tests/test_gaussian_chance_constraint.cpp docs/gaussian-chance-constraint.md examples/gaussian_chance_constraint_consumer.cpp cmake/tests/consumer/gaussian_chance_constraint.cpp
        src/interpolation.cpp include/control_library/interpolation.hpp tests/test_interpolation.cpp docs/interpolation.md
        src/natural_smoothing_spline.cpp include/control_library/natural_smoothing_spline.hpp
        tests/test_natural_smoothing_spline.cpp docs/natural-smoothing-spline.md
        cmake/tests/consumer/natural_smoothing_spline.cpp tests/smoothing_spline_exact_reference.py
        src/lyapunov.cpp include/control_library/lyapunov.hpp tests/test_lyapunov.cpp docs/continuous-lyapunov.md
        src/sylvester.cpp include/control_library/sylvester.hpp tests/test_sylvester.cpp docs/sylvester.md
        src/scalar_root.cpp include/control_library/scalar_root.hpp tests/test_scalar_root.cpp docs/scalar-root.md
        src/era.cpp include/control_library/era.hpp tests/test_era.cpp docs/era.md
        benchmarks/total_least_squares.cpp
        docs/fir.md
        docs/pbh-analysis.md
        docs/quadrature.md
        docs/total-least-squares.md
        docs/trust-region.md
        examples/total_least_squares.cpp
        include/control_library/fir.hpp
        include/control_library/pbh_analysis.hpp
        include/control_library/quadrature.hpp
        include/control_library/total_least_squares.hpp
        include/control_library/trust_region.hpp
        src/fir.cpp
        src/pbh_analysis.cpp
        src/quadrature.cpp
        src/total_least_squares.cpp
        src/trust_region.cpp
        tests/test_fir.cpp
        tests/test_pbh_analysis.cpp
        tests/test_quadrature.cpp
        tests/test_total_least_squares.cpp
        tests/test_trust_region.cpp
        src/square_root_recursive_least_squares.cpp include/control_library/square_root_recursive_least_squares.hpp tests/test_square_root_recursive_least_squares.cpp
        docs/square-root-recursive-least-squares.md examples/square_root_recursive_least_squares.cpp benchmarks/square_root_recursive_least_squares.cpp
        src/first_order_hold.cpp include/control_library/first_order_hold.hpp tests/test_first_order_hold.cpp docs/first-order-hold.md
        src/finite_horizon_gramians.cpp include/control_library/finite_horizon_gramians.hpp tests/test_finite_horizon_gramians.cpp
        docs/finite-horizon-gramians.md examples/finite_horizon_gramians.cpp benchmarks/finite_horizon_gramians.cpp
        src/modeling.cpp src/linear_mpc_detail.hpp src/quadratic_cost_accumulator.hpp src/shooting_qp.hpp src/pole_balancing.hpp src/covariance_boundary.hpp
        src/continuous_nmpc.cpp include/control_library/continuous_nmpc.hpp tests/test_continuous_nmpc.cpp
        src/scenario_nmpc.cpp include/control_library/scenario_nmpc.hpp tests/test_scenario_nmpc.cpp
        src/tube_nonlinear_mpc.cpp include/control_library/tube_nonlinear_mpc.hpp tests/test_tube_nonlinear_mpc.cpp
        benchmarks/continuous_nmpc.cpp benchmarks/robust_nmpc.cpp examples/continuous_joint_nmpc.cpp
        examples/nonlinear_tube_speed_control.cpp
        docs/continuous-nmpc.md docs/scenario-nmpc.md docs/nonlinear-tube-mpc.md
        docs/nmpc-robust-validation.md
        src/frequency_robustness.cpp include/control_library/frequency_robustness.hpp tests/test_frequency_robustness.cpp
        src/robust_output_feedback.cpp include/control_library/robust_output_feedback.hpp tests/test_robust_output_feedback.cpp
        docs/robust-control-workflow.md examples/robust_servo_design.cpp benchmarks/robust_control_workflow.cpp
        examples/pendulum.cpp tests/test_modeling.cpp
        benchmarks/statistics.cpp docs/architecture.md docs/ecosystem-2026-12.md
        docs/performance-method-inventory.csv
        docs/parameter-estimability.md cmake/tests/consumer/parameter_estimability.cpp
        docs/d-optimal-measurements.md cmake/tests/consumer/d_optimal_measurements.cpp
        src/d_optimal_allocation.cpp include/control_library/d_optimal_allocation.hpp
        tests/test_d_optimal_allocation.cpp benchmarks/d_optimal_allocation.cpp
        docs/d-optimal-allocation.md cmake/tests/consumer/d_optimal_allocation.cpp tests/d_optimal_allocation_exact_reference.py
        docs/anderson-acceleration.md cmake/tests/consumer/anderson_acceleration.cpp
        docs/isotonic-regression.md cmake/tests/consumer/isotonic_regression.cpp tests/isotonic_exact_reference.py
        src/weighted_total_variation.cpp include/control_library/weighted_total_variation.hpp
        tests/test_weighted_total_variation.cpp docs/weighted-total-variation.md
        cmake/tests/consumer/weighted_total_variation.cpp
        docs/capped-simplex-projection.md cmake/tests/consumer/capped_simplex_projection.cpp tests/capped_simplex_exact_reference.py
        docs/bounded-least-squares.md cmake/tests/consumer/bounded_least_squares.cpp tests/bounded_least_squares_exact_reference.py
        docs/group-sparse-least-squares.md cmake/tests/consumer/group_sparse_least_squares.cpp
        docs/variable-projection.md cmake/tests/consumer/variable_projection.cpp
        docs/profile-least-squares.md cmake/tests/consumer/profile_least_squares.cpp
        docs/sandwich-covariance.md cmake/tests/consumer/sandwich_covariance.cpp
        src/cluster_sandwich_covariance.cpp include/control_library/cluster_sandwich_covariance.hpp
        tests/test_cluster_sandwich_covariance.cpp docs/cluster-sandwich-covariance.md
        cmake/tests/consumer/cluster_sandwich_covariance.cpp tests/cluster_covariance_exact_reference.py
        docs/recursive-residual-diagnostics.md cmake/tests/consumer/recursive_residual_diagnostics.cpp
        docs/leave-group-out-least-squares.md cmake/tests/consumer/leave_group_out_least_squares.cpp
        docs/bounded-huber-regression.md cmake/tests/consumer/bounded_huber_regression.cpp
        docs/gaussian-imputation.md cmake/tests/consumer/gaussian_imputation.cpp
        docs/ridge-regularization-path.md cmake/tests/consumer/ridge_regularization_path.cpp
        docs/linear-quantile-regression.md cmake/tests/consumer/linear_quantile_regression.cpp
        docs/box-nonlinear-least-squares.md cmake/tests/consumer/box_nonlinear_least_squares.cpp
        docs/covariance-shrinkage.md cmake/tests/consumer/covariance_shrinkage.cpp
        docs/orthogonal-matching-pursuit.md cmake/tests/consumer/orthogonal_matching_pursuit.cpp
        docs/snapshot-pod.md cmake/tests/consumer/snapshot_pod.cpp
        docs/a-optimal-measurements.md cmake/tests/consumer/a_optimal_measurements.cpp
        docs/canonical-correlation.md cmake/tests/consumer/canonical_correlation.cpp
        docs/simpls-regression.md cmake/tests/consumer/simpls_regression.cpp
        docs/snapshot-dmd.md cmake/tests/consumer/snapshot_dmd.cpp
        docs/nonnegative-matrix-factorization.md cmake/tests/consumer/nonnegative_matrix_factorization.cpp
        docs/randomized-svd.md cmake/tests/consumer/randomized_svd.cpp
        src/pivoted_cholesky.cpp include/control_library/pivoted_cholesky.hpp
        tests/test_pivoted_cholesky.cpp benchmarks/pivoted_cholesky.cpp
        docs/pivoted-cholesky.md cmake/tests/consumer/pivoted_cholesky.cpp tests/pivoted_cholesky_exact_reference.py
        docs/frequent-directions.md cmake/tests/consumer/frequent_directions.cpp
        docs/principal-component-pursuit.md cmake/tests/consumer/principal_component_pursuit.cpp
        src/linear_gaussian_noise_em.cpp include/control_library/linear_gaussian_noise_em.hpp
        tests/test_linear_gaussian_noise_em.cpp benchmarks/linear_gaussian_noise_em.cpp
        docs/linear-gaussian-noise-em.md cmake/tests/consumer/linear_gaussian_noise_em.cpp
        src/deterministic_subspace_realization.cpp include/control_library/deterministic_subspace_realization.hpp
        tests/test_deterministic_subspace_realization.cpp benchmarks/deterministic_subspace_realization.cpp
        docs/deterministic-subspace-realization.md cmake/tests/consumer/deterministic_subspace_realization.cpp tests/deterministic_subspace_exact_reference.py
        src/tube_linear_mpc.cpp include/control_library/tube_linear_mpc.hpp
        tests/test_tube_linear_mpc.cpp examples/explicit_and_tube_mpc.cpp
        benchmarks/tube_linear_mpc.cpp docs/tube-linear-mpc.md
        examples/thermal_reduction_smoothing.cpp benchmarks/ecosystem_reference.cpp benchmarks/ecosystem_reference.py
        include/control_library/arx.hpp include/control_library/kalman_smoother.hpp
        include/control_library/krylov.hpp include/control_library/model_reduction.hpp
        include/control_library/sparse_quadratic_program.hpp include/control_library/steady_state_target.hpp include/control_library/tracking_design.hpp)
    if(NOT "${ARCHIVE_NAME}/${required}" IN_LIST entries)
        message(FATAL_ERROR "Source archive is missing ${required}")
    endif()
endforeach()
# Require the complete Arduino provider recipe, but never a generated/raw Eigen tree.
set(arduino_provider_required
    arduino/eigen/README.md
    arduino/eigen/adapter/LICENSE-MIT.txt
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
    arduino/eigen/adapter/avr/src/control_library/arduino/arduino_eigen.hpp
    arduino/eigen/adapter/src/control_library/arduino/arduino_eigen.hpp
    arduino/eigen/adapter/src/control_library/arduino/avr_eigen_std.hpp
    arduino/eigen/licenses/COPYING.APACHE
    arduino/eigen/licenses/COPYING.BSD
    arduino/eigen/licenses/COPYING.GPL
    arduino/eigen/licenses/COPYING.LGPL
    arduino/eigen/licenses/COPYING.MINPACK
    arduino/eigen/licenses/COPYING.MPL2
    arduino/eigen/licenses/COPYING.README
    arduino/eigen/patches/eigen-3.4.1-avr-stock-v4.patch
    arduino/eigen/profiles/avr-stock-fixed/library.properties
    arduino/eigen/profiles/avr-stock-fixed/src/ControlLibraryEigen.h
    arduino/eigen/profiles/modern-pristine/library.properties
    arduino/eigen/profiles/modern-pristine/src/ControlLibraryEigen.h
    arduino/eigen/provider.lock.json
    tools/generate_arduino_eigen.py
    tools/test_generate_arduino_eigen.py
    arduino/control-library-avr-experimental/control-api.lock.json
    arduino/control-library-avr-experimental/files/README.md
    arduino/control-library-avr-experimental/files/docs/arduino-eigen-fixed-gramians.md
    arduino/control-library-avr-experimental/files/docs/arduino-eigen-fixed-krylov-rank.md
    arduino/control-library-avr-experimental/files/docs/arduino-eigen-fixed-lqr-step.md
    arduino/control-library-avr-experimental/files/docs/arduino-eigen-fixed-state-space.md
    arduino/control-library-avr-experimental/files/docs/embedded-foundation.md
    arduino/control-library-avr-experimental/files/docs/embedded-portable-v2.md
    arduino/control-library-avr-experimental/files/examples/FixedFiniteHorizonGramians/FixedFiniteHorizonGramians.ino
    arduino/control-library-avr-experimental/files/examples/FixedKrylovRank/FixedKrylovRank.ino
    arduino/control-library-avr-experimental/files/examples/FixedLqrStep/FixedLqrStep.ino
    arduino/control-library-avr-experimental/files/examples/FixedStateSpaceObserver/FixedStateSpaceObserver.ino
    arduino/control-library-avr-experimental/files/examples/HeaterPid/HeaterPid.ino
    arduino/control-library-avr-experimental/files/examples/HysteresisTemperature/HysteresisTemperature.ino
    arduino/control-library-avr-experimental/files/examples/IndependentFixedGramiansSmoke/IndependentFixedGramiansSmoke.ino
    arduino/control-library-avr-experimental/files/examples/IndependentFixedKrylovSmoke/IndependentFixedKrylovSmoke.ino
    arduino/control-library-avr-experimental/files/examples/IndependentFixedStateSpaceSmoke/IndependentFixedStateSpaceSmoke.ino
    arduino/control-library-avr-experimental/files/examples/PortableControlSmoke/PortableControlSmoke.ino
    arduino/control-library-avr-experimental/files/examples/PortableV2DoubleSmoke/PortableV2DoubleSmoke.ino
    arduino/control-library-avr-experimental/files/examples/PortableV2FloatSmoke/PortableV2FloatSmoke.ino
    arduino/control-library-avr-experimental/files/examples/ScalarKalmanTinyCovarianceSmoke/ScalarKalmanTinyCovarianceSmoke.ino
    arduino/control-library-avr-experimental/files/examples/ScalarSignalEstimation/ScalarSignalEstimation.ino
    arduino/control-library-avr-experimental/files/library.properties
    arduino/control-library-avr-experimental/files/src/ControlLibrary.h
    arduino/control-library-avr-experimental/files/src/ControlLibraryEigen.h
    arduino/control-library-avr-experimental/files/src/ControlLibraryEmbedded.h
    arduino/control-library-avr-experimental/files/src/control_library/arduino/fixed_finite_horizon_gramians.hpp
    arduino/control-library-avr-experimental/files/src/control_library/arduino/fixed_krylov_rank.hpp
    arduino/control-library-avr-experimental/files/src/control_library/arduino/fixed_lqr_step.hpp
    arduino/control-library-avr-experimental/files/src/control_library/arduino/fixed_state_space.hpp
    arduino/control-library-avr-experimental/files/src/control_library/embedded.hpp
    arduino/control-library-avr-experimental/files/src/control_library/embedded/blocks.hpp
    arduino/control-library-avr-experimental/files/src/control_library/embedded/controllers.hpp
    arduino/control-library-avr-experimental/files/src/control_library/embedded/core.hpp
    arduino/control-library-avr-experimental/files/src/control_library/embedded/estimators.hpp
    arduino/control-library-avr-experimental/files/src/control_library/embedded/filters.hpp
    arduino/control-library-avr-experimental/generate.py
    arduino/eigen-avr-experimental/files/README.md
    arduino/eigen-avr-experimental/files/examples/BoundedCoreSmoke/BoundedCoreSmoke.ino
    arduino/eigen-avr-experimental/files/examples/FixedCoreLUSmoke/FixedCoreLUSmoke.ino
    arduino/eigen-avr-experimental/files/examples/TwoTUProfile/TwoTUProfile.ino
    arduino/eigen-avr-experimental/files/examples/TwoTUProfile/demo.cpp
    arduino/eigen-avr-experimental/files/examples/TwoTUProfile/demo.hpp
    arduino/eigen-avr-experimental/files/library.properties
    arduino/eigen-avr-experimental/files/src/ControlLibraryEigenPristineAVR.h
    arduino/eigen-avr-experimental/files/src/control_library/arduino/pristine_external/avr_eigen_external_nested_v2b.hpp
    arduino/eigen-avr-experimental/files/src/control_library/arduino/pristine_external/avr_stdlib_adapter.hpp
    arduino/eigen-avr-experimental/files/src/control_library/arduino/pristine_external/bounded_eigen_storage_v2.hpp
    arduino/eigen-avr-experimental/files/src/control_library/arduino/pristine_external/pristine-config.hpp
    arduino/eigen-avr-experimental/files/src/control_library/arduino/pristine_external/profile_anchor.cpp
    arduino/eigen-avr-experimental/files/src/limits
    arduino/eigen-avr-experimental/generate.py
    arduino/eigen-avr-experimental/licenses/ControlLibrary-adapter-MIT.txt
    arduino/eigen-avr-experimental/licenses/Eigen/COPYING.APACHE
    arduino/eigen-avr-experimental/licenses/Eigen/COPYING.BSD
    arduino/eigen-avr-experimental/licenses/Eigen/COPYING.GPL
    arduino/eigen-avr-experimental/licenses/Eigen/COPYING.LGPL
    arduino/eigen-avr-experimental/licenses/Eigen/COPYING.MINPACK
    arduino/eigen-avr-experimental/licenses/Eigen/COPYING.MPL2
    arduino/eigen-avr-experimental/licenses/Eigen/COPYING.README
    arduino/eigen-avr-experimental/locks/avrstl-provider.lock.json
    arduino/eigen-avr-experimental/locks/eigen-provider.lock.json
    arduino/eigen-avr-experimental/locks/package-profile.lock.json
    arduino/control-library/README.md
    arduino/control-library/_v3_marker_guard.py
    arduino/control-library/canonical.lock.json
    arduino/control-library/generate.py
    arduino/control-library/plan-v2b-resolver.py
    arduino/control-library/plan.py
    arduino/control-library/planning-proof.json
    arduino/control-library/resolver-v2b-proof.json
    arduino/control-library/validation-matrix.json
)
foreach(required IN LISTS arduino_provider_required)
    if(NOT "${ARCHIVE_NAME}/${required}" IN_LIST entries)
        message(FATAL_ERROR "Source archive is missing Arduino provider input: ${required}")
    endif()
endforeach()
if(NOT "${ARCHIVE_NAME}/docs/arduino-eigen-provider.md" IN_LIST entries)
    message(FATAL_ERROR "Source archive is missing Arduino provider guide")
endif()
set(arduino_provider_directories)
foreach(required IN LISTS arduino_provider_required)
    get_filename_component(parent "${required}" DIRECTORY)
    while(NOT parent STREQUAL "" AND NOT parent STREQUAL ".")
        list(APPEND arduino_provider_directories "${parent}")
        get_filename_component(parent "${parent}" DIRECTORY)
    endwhile()
endforeach()
string(LENGTH "${ARCHIVE_NAME}/" provider_prefix_length)
foreach(entry IN LISTS entries)
    string(FIND "${entry}" "${ARCHIVE_NAME}/" provider_prefix_at)
    if(provider_prefix_at EQUAL 0)
        string(SUBSTRING "${entry}" ${provider_prefix_length} -1 provider_relative)
        string(REGEX REPLACE "/$" "" provider_relative "${provider_relative}")
        string(TOLOWER "${provider_relative}" provider_relative_folded)
        if(provider_relative_folded MATCHES "^arduino(/|$)" OR
           provider_relative_folded STREQUAL "tools/generate_arduino_eigen.py" OR
           provider_relative_folded STREQUAL "tools/test_generate_arduino_eigen.py")
            if(NOT provider_relative IN_LIST arduino_provider_required AND
               NOT provider_relative IN_LIST arduino_provider_directories)
                message(FATAL_ERROR "Unexpected generated/raw Arduino provider archive entry: ${provider_relative}")
            endif()
        endif()
    endif()
endforeach()
# The handbook has an explicit source-only scope. A generated chapter PDF,
# raster page, TeX cache or unregistered file must not enter the source ZIP.
set(handbook_required
    handbook/README.md
    handbook/chapters.json
    handbook/chapters/arduino-embedded-profile/body.tex
    handbook/chapters/arduino-embedded-profile/refs.bib
    handbook/chapters/arduino-embedded-profile/standalone.tex
    handbook/chapters/page-cusum/analytical-reference.csv
    handbook/chapters/page-cusum/body.tex
    handbook/chapters/page-cusum/calibration-analytic-enumeration.csv
    handbook/chapters/page-cusum/references.bib
    handbook/chapters/page-cusum/standalone.tex
    handbook/chapters/scalar-root/body.tex
    handbook/chapters/scalar-root/figures/scalar-root-trace.pdf
    handbook/chapters/scalar-root/references.bib
    handbook/chapters/scalar-root/standalone.tex
    handbook/chapters/yule-walker/body.tex
    handbook/chapters/yule-walker/references.bib
    handbook/chapters/yule-walker/standalone.tex
    handbook/examples/page-cusum/inline-example.cpp
    handbook/examples/scalar-root/CMakeLists.txt
    handbook/examples/scalar-root/README.md
    handbook/examples/scalar-root/analytical-reference.csv
    handbook/examples/scalar-root/analytical-reference.json
    handbook/examples/scalar-root/example.cpp
    handbook/examples/scalar-root/observed-terminal.csv
    handbook/examples/scalar-root/observed-trace.csv
    handbook/examples/scalar-root/plot_trace.py
    handbook/examples/yule-walker/README.md
    handbook/examples/yule-walker/analytic-reference.csv
    handbook/examples/yule-walker/example.cpp
    handbook/handbook.tex
    handbook/shared/embedded-method-primary-refs.bib
    handbook/shared/macros.tex
    handbook/shared/preamble.tex
    handbook/verification/arduino-embedded-profile.json
    handbook/verification/page-cusum-focused-inline-native.json
    handbook/verification/page-cusum.json
    handbook/verification/scalar-root-actual.json
    handbook/verification/scalar-root.json
    handbook/verification/yule-walker-focused-native.json
    handbook/verification/yule-walker.json
)
foreach(required IN LISTS handbook_required)
    if(NOT "${ARCHIVE_NAME}/${required}" IN_LIST entries)
        message(FATAL_ERROR "Source archive is missing handbook source input: ${required}")
    endif()
endforeach()
set(handbook_directories)
foreach(required IN LISTS handbook_required)
    get_filename_component(parent "${required}" DIRECTORY)
    while(NOT parent STREQUAL "" AND NOT parent STREQUAL ".")
        list(APPEND handbook_directories "${parent}")
        get_filename_component(parent "${parent}" DIRECTORY)
    endwhile()
endforeach()
foreach(entry IN LISTS entries)
    string(FIND "${entry}" "${ARCHIVE_NAME}/" handbook_prefix_at)
    if(handbook_prefix_at EQUAL 0)
        string(SUBSTRING "${entry}" ${provider_prefix_length} -1 handbook_relative)
        string(REGEX REPLACE "/$" "" handbook_relative "${handbook_relative}")
        string(TOLOWER "${handbook_relative}" handbook_relative_folded)
        if(handbook_relative_folded MATCHES "^handbook(/|$)")
            if(NOT handbook_relative IN_LIST handbook_required AND
               NOT handbook_relative IN_LIST handbook_directories)
                message(FATAL_ERROR "Unexpected generated/unregistered handbook archive entry: ${handbook_relative}")
            endif()
        endif()
    endif()
endforeach()
# Locked Arduino recipes and exact handbook sources must arrive byte-for-byte.
# Extract only the explicit recipe inputs and Git attributes into a fresh
# directory under this test's output root. Validate paths before extraction;
# reject symlink/aliased targets and retain evidence if a comparison fails.
get_filename_component(source_root "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
file(REAL_PATH "${OUTPUT_DIR}" provider_output_real)
string(RANDOM LENGTH 16 ALPHABET 0123456789abcdef provider_nonce)
set(provider_check_dir "${provider_output_real}/arduino-bytecheck-${provider_nonce}")
if(EXISTS "${provider_check_dir}" OR IS_SYMLINK "${provider_check_dir}")
    message(FATAL_ERROR "Arduino recipe byte check requires fresh private directory")
endif()
file(MAKE_DIRECTORY "${provider_check_dir}")
file(REAL_PATH "${provider_check_dir}" provider_check_real)
if(NOT provider_check_real STREQUAL provider_check_dir)
    message(FATAL_ERROR "Arduino recipe byte check directory resolves unexpectedly")
endif()
set(provider_raw_required ${arduino_provider_required} ${handbook_required} .gitattributes)
set(provider_archive_members)
foreach(required IN LISTS provider_raw_required)
    list(APPEND provider_archive_members "${ARCHIVE_NAME}/${required}")
endforeach()
execute_process(COMMAND "${CMAKE_COMMAND}" -E tar xf
    "${provider_output_real}/${ARCHIVE_NAME}.zip" -- ${provider_archive_members}
    WORKING_DIRECTORY "${provider_check_dir}" COMMAND_ERROR_IS_FATAL ANY)
foreach(required IN LISTS provider_raw_required)
    set(expected_source "${source_root}/${required}")
    set(extracted_file "${provider_check_dir}/${ARCHIVE_NAME}/${required}")
    if(NOT EXISTS "${expected_source}" OR IS_DIRECTORY "${expected_source}" OR IS_SYMLINK "${expected_source}"
       OR NOT EXISTS "${extracted_file}" OR IS_DIRECTORY "${extracted_file}" OR IS_SYMLINK "${extracted_file}")
        if(required IN_LIST handbook_required)
            message(FATAL_ERROR "Missing/nonregular handbook source input: ${required}")
        endif()
        message(FATAL_ERROR "Missing/nonregular Arduino recipe input: ${required}")
    endif()
    file(REAL_PATH "${extracted_file}" extracted_real)
    if(NOT extracted_real STREQUAL extracted_file)
        if(required IN_LIST handbook_required)
            message(FATAL_ERROR "Aliased extracted handbook source path: ${required}")
        endif()
        message(FATAL_ERROR "Aliased extracted Arduino recipe path: ${required}")
    endif()
    file(SHA256 "${expected_source}" expected_sha)
    file(SHA256 "${extracted_file}" extracted_sha)
    if(NOT expected_sha STREQUAL extracted_sha)
        if(required IN_LIST handbook_required)
            message(FATAL_ERROR "Handbook source bytes differ in source archive: ${required}")
        endif()
        message(FATAL_ERROR "Arduino recipe bytes differ in source archive: ${required}")
    endif()
endforeach()
file(REAL_PATH "${provider_check_dir}" provider_check_final)
if(NOT provider_check_final STREQUAL provider_check_dir OR IS_SYMLINK "${provider_check_dir}")
    message(FATAL_ERROR "Refusing to clean redirected Arduino recipe byte check directory")
endif()
file(REMOVE_RECURSE "${provider_check_dir}")
# Require every C++ implementation and header from the source directories, not
# just the historical list above. New methods and private shared kernels must
# not disappear silently from a source release.
file(GLOB_RECURSE source_code RELATIVE "${source_root}" LIST_DIRECTORIES false
    "${source_root}/src/*.cpp" "${source_root}/src/*.hpp"
    "${source_root}/include/*.cpp" "${source_root}/include/*.hpp"
    "${source_root}/tests/*.cpp" "${source_root}/tests/*.hpp"
    "${source_root}/examples/*.cpp" "${source_root}/examples/*.hpp"
    "${source_root}/benchmarks/*.cpp" "${source_root}/benchmarks/*.hpp")
foreach(required IN LISTS source_code)
    if(required MATCHES "(^|/)([.]([^/]+)|build|_build|cmake-build-[^/]*|_CPack_Packages)(/|$)")
        continue()
    endif()
    if(NOT "${ARCHIVE_NAME}/${required}" IN_LIST entries)
        message(FATAL_ERROR "Source archive is missing C++ code: ${required}")
    endif()
endforeach()
foreach(entry IN LISTS entries)
    if(entry MATCHES "/(build|_build|[.]git|[.]agents|[.]aws|[.]codex|cmake-build-[^/]*|_CPack_Packages)/|/AGENTS[.]md$")
        message(FATAL_ERROR "Unexpected private or generated entry: ${entry}")
    endif()
endforeach()

