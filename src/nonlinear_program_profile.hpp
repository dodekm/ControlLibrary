#pragma once

#include <cstddef>

namespace control_library::detail {

struct NonlinearProgramProfile {
    double multiple_shooting_constraint_callback_ms{0.0};
    double multiple_shooting_constraint_buffer_init_ms{0.0};
    std::size_t multiple_shooting_constraint_callback_calls{0};
    double exact_qp_assembly_ms{0.0};
    double exact_qp_setup_ms{0.0};
    double exact_qp_solve_ms{0.0};
    std::size_t exact_qp_calls{0};
    std::size_t exact_qp_solve_attempts{0};
    std::size_t exact_qp_warm_started_calls{0};
    std::size_t exact_qp_cold_retries{0};
    std::size_t exact_qp_iterations{0};
    std::size_t exact_qp_budget_exhaustions{0};
    double direct_equality_qp_ms{0.0};
    std::size_t direct_equality_qp_attempts{0};
    std::size_t direct_equality_qp_successes{0};
    double shooting_structured_ms{0.0};
    double shooting_dense_materialization_ms{0.0};
    std::size_t shooting_structured_attempts{0};
    std::size_t shooting_structured_successes{0};
    std::size_t shooting_structured_updated_successes{0};
    std::size_t shooting_dense_materializations{0};
    std::size_t shooting_max_rank{0};
    std::size_t shooting_splitting_attempts{0};
    std::size_t shooting_splitting_successes{0};
    std::size_t shooting_splitting_iterations{0};
    double shooting_splitting_ms{0.0};
    double banded_setup_ms{0.0};
    double banded_solve_ms{0.0};
    double banded_materialization_ms{0.0};
    std::size_t banded_qp_calls{0};
    std::size_t banded_qp_successes{0};
    std::size_t banded_qp_low_rank_successes{0};
    std::size_t banded_model_fallbacks{0};
    std::size_t banded_bfgs_updates{0};
    std::size_t banded_max_rank{0};
    std::size_t banded_free_factorizations{0};
    double relaxed_qp_assembly_ms{0.0};
    double relaxed_qp_setup_ms{0.0};
    double relaxed_qp_solve_ms{0.0};
    std::size_t relaxed_qp_calls{0};
    std::size_t relaxed_qp_iterations{0};
    std::size_t relaxed_qp_budget_exhaustions{0};
};

#if defined(CONTROLLIBRARY_ENABLE_NLP_PROFILE)
void reset_nonlinear_program_profile() noexcept;
NonlinearProgramProfile& mutable_nonlinear_program_profile() noexcept;
NonlinearProgramProfile nonlinear_program_profile() noexcept;
#endif

} // namespace control_library::detail
