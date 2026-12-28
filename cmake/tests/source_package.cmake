cmake_minimum_required(VERSION 3.20)

# CPack can report success for a valid but empty ZIP. Check the actual archive,
# including the inputs needed to configure its default build and its tests.
execute_process(COMMAND "${CMAKE_CPACK_COMMAND}" --config "${CPACK_CONFIG}" -G ZIP -B "${OUTPUT_DIR}"
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" -E tar tf "${OUTPUT_DIR}/${ARCHIVE_NAME}.zip"
    OUTPUT_VARIABLE contents COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" entries "${contents}")
foreach(required IN ITEMS CMakeLists.txt LICENSE cmake/ControlLibraryConfig.cmake.in
        cmake/documentation/CMakeLists.txt cmake/documentation/Doxyfile.in
        cmake/documentation/VerifyReference.cmake
        docs/reference/index.md docs/reference/modules.dox docs/reference/examples.dox
        cmake/tests/source_package.cmake cmake/tests/cross_defaults.cmake
        cmake/toolchains/stm32-m4f.cmake cmake/toolchains/esp32-gcc.cmake
        cmake/tests/stm32/CMakeLists.txt cmake/tests/stm32/smoke.cpp
        cmake/tests/esp32_link/link.cmake cmake/tests/esp32_link/smoke.cpp
        docs/stm32.md docs/esp32.md include/control_library/control_library.hpp
        src/modeling.cpp src/linear_mpc_detail.hpp src/quadratic_cost_accumulator.hpp src/shooting_qp.hpp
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
foreach(entry IN LISTS entries)
    if(entry MATCHES "/(build|_build|[.]git|[.]agents|[.]aws|[.]codex|_CPack_Packages)/|/AGENTS[.]md$")
        message(FATAL_ERROR "Unexpected private or generated entry: ${entry}")
    endif()
endforeach()

