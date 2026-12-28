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
    src/experiment_design.cpp
    src/output_sensitivity.cpp
    src/regression.cpp
    src/robust_least_squares.cpp
    src/analysis.cpp
    src/optimal.cpp
    src/estimation.cpp
    src/unscented_kalman_filter.cpp
    src/particle_filter.cpp
    src/moving_horizon_estimation.cpp
    src/optimization.cpp
    src/quadratic_program.cpp
    src/parametric_quadratic_program.cpp
    src/semidefinite_program.cpp
    src/robust_state_feedback.cpp
    src/robust_output_feedback.cpp
    src/nonlinear_program.cpp
    src/controllers.cpp
    src/mpc.cpp
    src/explicit_linear_mpc.cpp
    src/tube_linear_mpc.cpp
    src/robotics.cpp
    src/rigid_body_dynamics.cpp
    src/simulation.cpp
    src/discretization.cpp
    src/interconnections.cpp
    src/trajectory_optimization.cpp
    src/multiple_shooting.cpp
    src/continuous_nmpc.cpp
    src/scenario_nmpc.cpp
    src/tube_nonlinear_mpc.cpp
    src/iterative_lqr.cpp
    src/arx.cpp
    src/kalman_smoother.cpp
    src/krylov.cpp
    src/model_reduction.cpp
    src/sparse_quadratic_program.cpp
    src/steady_state_target.cpp
    src/tracking_design.cpp
)

foreach(source IN LISTS CONTROLLIBRARY_SOURCES)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
        message(FATAL_ERROR "Required ControlLibrary source is missing: ${source}")
    endif()
endforeach()

add_library(ControlLibrary STATIC ${CONTROLLIBRARY_SOURCES})
add_library(ControlLibrary::ControlLibrary ALIAS ControlLibrary)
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

install(TARGETS ControlLibrary EXPORT ControlLibraryTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
    message(FATAL_ERROR "Required project license file is missing: LICENSE")
endif()
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/ControlLibrary)
set(CONTROLLIBRARY_EXAMPLES
    pendulum identification particle_filter inverse_kinematics frequency_response_batch
    nonlinear_trajectory robot_drive thermal_identification explicit_and_tube_mpc
    joint_nonlinear_mpc continuous_joint_nmpc nonlinear_tube_speed_control thermal_experiment
    thermal_reduction_smoothing robust_servo_design)
foreach(example_name IN LISTS CONTROLLIBRARY_EXAMPLES)
    set(example_source "examples/${example_name}.cpp")
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${example_source}")
        message(FATAL_ERROR "Required ControlLibrary example is missing: ${example_source}")
    endif()
    install(FILES "${example_source}"
        DESTINATION ${CMAKE_INSTALL_DATADIR}/ControlLibrary/examples)
endforeach()
install(FILES README.md CONTRIBUTING.md LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/ControlLibrary)
install(DIRECTORY docs/ DESTINATION ${CMAKE_INSTALL_DATADIR}/ControlLibrary/docs)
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
        modeling optimal optimization controllers robotics discretization interconnections
        trajectory_optimization differentiation ode statistics robust_least_squares
        continuous_discrete_ekf rigid_body_dynamics boundary_value experiment_design quadratic_program
        nonlinear_program multiple_shooting continuous_nmpc scenario_nmpc output_sensitivity regression unscented_kalman_filter
        particle_filter moving_horizon_estimation parametric_quadratic_program semidefinite_program
        robust_state_feedback robust_output_feedback frequency_response_design frequency_robustness explicit_linear_mpc tube_linear_mpc tube_nonlinear_mpc iterative_lqr hybrid_simulation
        arx kalman_smoother krylov model_reduction sparse_quadratic_program steady_state_target tracking_design)
    foreach(test_name IN LISTS CONTROLLIBRARY_TESTS)
        set(test_source "tests/test_${test_name}.cpp")
        if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${test_source}")
            message(FATAL_ERROR "Required ControlLibrary test is missing: ${test_source}")
        endif()
        add_executable(test_${test_name} "${test_source}")
        target_link_libraries(test_${test_name} PRIVATE ControlLibrary::ControlLibrary)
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
add_executable(benchmark_cross_domain_methods EXCLUDE_FROM_ALL benchmarks/cross_domain_methods.cpp)
target_link_libraries(benchmark_cross_domain_methods PRIVATE ControlLibrary::ControlLibrary)
add_executable(benchmark_statistics EXCLUDE_FROM_ALL benchmarks/statistics.cpp)
target_link_libraries(benchmark_statistics PRIVATE ControlLibrary::ControlLibrary)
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
install(FILES CMakeLists.txt README.md CONTRIBUTING.md LICENSE
    DESTINATION . COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
install(FILES .clang-format .gitignore
    DESTINATION . COMPONENT ${_source_component} EXCLUDE_FROM_ALL OPTIONAL)
install(FILES .github/workflows/ci.yml
    DESTINATION .github/workflows COMPONENT ${_source_component} EXCLUDE_FROM_ALL OPTIONAL)
install(FILES docs/performance-method-inventory.csv
    DESTINATION docs COMPONENT ${_source_component} EXCLUDE_FROM_ALL)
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
    PATTERN "_build" EXCLUDE PATTERN "cmake-build-*" EXCLUDE)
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
