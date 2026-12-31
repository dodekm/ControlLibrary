/// @file
/// @brief Fixed-size Eigen-backed discrete state-space operations for constrained targets.
/// @ingroup cl_modeling
#pragma once
#if defined(ARDUINO)
#include <ControlLibraryEigen.h>
#else
#include <Eigen/Core>
#endif
#include <control_library/embedded/core.hpp>

namespace control_library { namespace arduino_profile {

/// @cond CONTROL_LIBRARY_EIGEN_FIXED_INTERNAL
namespace fixed_eigen_detail {
template<class R,int Rows,int Cols,bool Nonempty=(Rows>0 && Cols>0)>
struct matrix_access;
template<class R,int Rows,int Cols>
struct matrix_access<R,Rows,Cols,true> {
    static bool finite(const Eigen::Matrix<R,Rows,Cols>& mat) noexcept {
        // Two loops avoid adding our own Rows*Cols dimension product on a target
        // whose Eigen::Index or int may be narrow. Upstream Eigen still controls
        // its actual compile-time object sizes and addressable storage.
        for (int c=0;c<Cols;++c)for (int r=0;r<Rows;++r)
            if (!embedded::detail::finite(mat(r,c)))return false;
        return true;
    }
    static void copy(Eigen::Matrix<R,Rows,Cols>& dst,const Eigen::Matrix<R,Rows,Cols>& src) noexcept {dst=src;}
};
template<class R,int Rows,int Cols>
struct matrix_access<R,Rows,Cols,false> {
    static bool finite(const Eigen::Matrix<R,Rows,Cols>&) noexcept {return true;}
    static void copy(Eigen::Matrix<R,Rows,Cols>&,const Eigen::Matrix<R,Rows,Cols>&) noexcept {}
};
template<class R,int Rows,int Cols>
inline bool finite(const Eigen::Matrix<R,Rows,Cols>& mat) noexcept {return matrix_access<R,Rows,Cols>::finite(mat);}
template<class R,int Rows,int Cols>
inline void copy(Eigen::Matrix<R,Rows,Cols>& dst,const Eigen::Matrix<R,Rows,Cols>& src) noexcept {matrix_access<R,Rows,Cols>::copy(dst,src);}
template<class R,int Rows,bool Nonempty=(Rows>0)> struct subtract_column;
template<class R,int Rows> struct subtract_column<R,Rows,true> {
    static bool run(Eigen::Matrix<R,Rows,1>& dst,const Eigen::Matrix<R,Rows,1>& lhs,
                    const Eigen::Matrix<R,Rows,1>& rhs) noexcept {
        for (int i=0;i<Rows;++i)dst(i)=lhs(i)-rhs(i);
        return finite(dst);
    }
};
template<class R,int Rows> struct subtract_column<R,Rows,false> {
    static bool run(Eigen::Matrix<R,Rows,1>&,const Eigen::Matrix<R,Rows,1>&,
                    const Eigen::Matrix<R,Rows,1>&) noexcept {return true;}
};
// Skip empty products explicitly instead of instantiating an Eigen product
// evaluator with a zero inner dimension. The objects remain Eigen matrices.
template<class R,int Rows,int Inner,bool Nonempty=(Rows>0 && Inner>0)>
struct add_product;
template<class R,int Rows,int Inner>
struct add_product<R,Rows,Inner,true> {
    static void run(Eigen::Matrix<R,Rows,1>& dst,const Eigen::Matrix<R,Rows,Inner>& a,
                    const Eigen::Matrix<R,Inner,1>& x) noexcept {
        // dst is a local independent result, never one of a/x.
        dst.noalias() += a*x;
    }
};
template<class R,int Rows,int Inner>
struct add_product<R,Rows,Inner,false> {
    static void run(Eigen::Matrix<R,Rows,1>&,const Eigen::Matrix<R,Rows,Inner>&,
                    const Eigen::Matrix<R,Inner,1>&) noexcept {}
};
template<class R,int Rows,int Cols,bool Nonempty=(Rows>0 && Cols>0)>
struct zero_matrix;
template<class R,int Rows,int Cols> struct zero_matrix<R,Rows,Cols,true> {
    static void run(Eigen::Matrix<R,Rows,Cols>& x) noexcept {x.setZero();}
};
template<class R,int Rows,int Cols> struct zero_matrix<R,Rows,Cols,false> {
    static void run(Eigen::Matrix<R,Rows,Cols>&) noexcept {}
};
template<class R,int Rows,int Cols>
inline void zero(Eigen::Matrix<R,Rows,Cols>& x) noexcept {zero_matrix<R,Rows,Cols>::run(x);}
// Materialize independent finite vector results. Coefficients and products
// stay native Eigen scalar arithmetic; no dynamic workspace or custom matrix.
template<class R,int Rows,int Inner1,int Inner2>
inline bool affine(const Eigen::Matrix<R,Rows,Inner1>& a,const Eigen::Matrix<R,Inner1,1>& x,
                   const Eigen::Matrix<R,Rows,Inner2>& b,const Eigen::Matrix<R,Inner2,1>& u,
                   Eigen::Matrix<R,Rows,1>& dst) noexcept {
    zero(dst);add_product<R,Rows,Inner1>::run(dst,a,x);add_product<R,Rows,Inner2>::run(dst,b,u);
    return finite(dst);
}
} // namespace fixed_eigen_detail
/// @endcond

/// @brief Fixed-size discrete model x[k+1]=A*x[k]+B*u[k], y[k]=C*x[k]+D*u[k].
/// @details Native Eigen fixed-size storage. A positive fixed state dimension is
/// required; input/output dimensions may be zero. No architecture-dependent cap;
/// upstream Eigen compile-time layout, target RAM/Flash, stack and latency apply.
/// @tparam Real Native float or double scalar (including binary32 double).
/// @tparam States Positive compile-time number of state components.
/// @tparam Inputs Nonnegative compile-time number of input components.
/// @tparam Outputs Nonnegative compile-time number of output components.
template<class Real,int States,int Inputs,int Outputs>
struct FixedDiscreteStateSpace {
    static_assert(States>0 && Inputs>=0 && Outputs>=0,"Fixed model dimensions outside their mathematical domain");
    typedef Eigen::Matrix<Real,States,1> State; ///< Eigen state column.
    typedef Eigen::Matrix<Real,Inputs,1> Input; ///< Eigen held-input column.
    typedef Eigen::Matrix<Real,Outputs,1> Output; ///< Eigen measured-output column.
    Eigen::Matrix<Real,States,States> A; ///< Fixed state transition matrix.
    Eigen::Matrix<Real,States,Inputs> B; ///< Fixed held-input matrix.
    Eigen::Matrix<Real,Outputs,States> C; ///< Fixed output matrix.
    Eigen::Matrix<Real,Outputs,Inputs> D; ///< Fixed direct feedthrough matrix.
    Real sample_time; ///< Finite positive nominal sample period in seconds.
    /// @brief Initialize zero model matrices and an unconfigured (zero) period.
    FixedDiscreteStateSpace() noexcept : sample_time(Real(0)) {
        fixed_eigen_detail::zero(A);fixed_eigen_detail::zero(B);
        fixed_eigen_detail::zero(C);fixed_eigen_detail::zero(D);
    }
};

/// @brief Validate a fixed discrete model's finite coefficients and sample period.
/// @tparam Real Native scalar.
/// @tparam States Positive state dimension.
/// @tparam Inputs Nonnegative input dimension.
/// @tparam Outputs Nonnegative output dimension.
/// @param model Fixed discrete model, read-only.
/// @return Success or invalid configuration (no stability or observability claim).
template<class Real,int States,int Inputs,int Outputs>
inline embedded::Status validate_fixed_model(const FixedDiscreteStateSpace<Real,States,Inputs,Outputs>& model) noexcept {
    if (!embedded::detail::finite(model.sample_time)||!(model.sample_time>Real(0))||
        !fixed_eigen_detail::finite(model.A)||!fixed_eigen_detail::finite(model.B)||
        !fixed_eigen_detail::finite(model.C)||!fixed_eigen_detail::finite(model.D))return embedded::Status::invalid_configuration;
    return embedded::Status::ok;
}

/// @brief Compute the node k+1 state for the held input over interval k.
/// @details No hidden time integration; this is the supplied discrete model.
/// Independent local result permits state/input/output argument aliasing when
/// their Eigen types coincide. Nonfinite computed results are refused before
/// any output is written; severe finite cancellation is not exactly replayed.
/// @tparam Real Native scalar.
/// @tparam States Positive state dimension.
/// @tparam Inputs Nonnegative input dimension.
/// @tparam Outputs Nonnegative output dimension.
/// @param model Finite fixed discrete model and positive nominal period.
/// @param state Finite node k state.
/// @param input Finite held input on interval k.
/// @param next Output state changed only on success.
/// @return Success, invalid configuration/input, or numerical failure.
template<class Real,int States,int Inputs,int Outputs>
inline embedded::Status fixed_discrete_step(const FixedDiscreteStateSpace<Real,States,Inputs,Outputs>& model,
                                             const Eigen::Matrix<Real,States,1>& state,
                                             const Eigen::Matrix<Real,Inputs,1>& input,
                                             Eigen::Matrix<Real,States,1>& next) noexcept {
    const embedded::Status valid=validate_fixed_model(model);if (!embedded::succeeded(valid))return valid;
    if (!fixed_eigen_detail::finite(state)||!fixed_eigen_detail::finite(input))return embedded::Status::invalid_input;
    Eigen::Matrix<Real,States,1> result;
    if (!fixed_eigen_detail::affine(model.A,state,model.B,input,result))return embedded::Status::numerical_failure;
    next=result;return embedded::Status::ok;
}

/// @brief Compute output at node k before propagating the model.
/// @tparam Real Native scalar.
/// @tparam States Positive state dimension.
/// @tparam Inputs Nonnegative input dimension.
/// @tparam Outputs Nonnegative output dimension.
/// @param model Finite fixed discrete model and positive nominal period.
/// @param state Finite state at measurement time.
/// @param input Finite input at measurement time (direct feedthrough).
/// @param output Output vector changed only on success.
/// @return Success, invalid configuration/input, or numerical failure.
template<class Real,int States,int Inputs,int Outputs>
inline embedded::Status fixed_discrete_output(const FixedDiscreteStateSpace<Real,States,Inputs,Outputs>& model,
                                               const Eigen::Matrix<Real,States,1>& state,
                                               const Eigen::Matrix<Real,Inputs,1>& input,
                                               Eigen::Matrix<Real,Outputs,1>& output) noexcept {
    const embedded::Status valid=validate_fixed_model(model);if (!embedded::succeeded(valid))return valid;
    if (!fixed_eigen_detail::finite(state)||!fixed_eigen_detail::finite(input))return embedded::Status::invalid_input;
    Eigen::Matrix<Real,Outputs,1> result;
    if (!fixed_eigen_detail::affine(model.C,state,model.D,input,result))return embedded::Status::numerical_failure;
    fixed_eigen_detail::copy(output,result);return embedded::Status::ok;
}

/// @brief Fixed-size Eigen Luenberger observer with caller-selected innovation gain.
/// @details Same start-node convention as the existing dynamic DiscreteObserver:
/// xhat[k+1] = A*xhat[k] + B*u[k] + L*(y[k] - C*xhat[k] - D*u[k]).
/// Model/gain are validated at configure, then held private. Each successful step
/// atomically advances state. There is no pole-placement/stability claim or
/// automatic gain design. Arithmetic is native Eigen, not the existing desktop
/// method's exact cancellation replay; finite approximation/range loss is possible.
/// @tparam Real Native float or double scalar.
/// @tparam States Positive state dimension.
/// @tparam Inputs Nonnegative input dimension.
/// @tparam Outputs Nonnegative measured-output dimension.
template<class Real,int States,int Inputs,int Outputs>
class FixedDiscreteObserver {
  public:
    typedef FixedDiscreteStateSpace<Real,States,Inputs,Outputs> Model; ///< Fixed Eigen model type.
    typedef typename Model::State State; ///< Fixed Eigen state column.
    typedef typename Model::Input Input; ///< Fixed Eigen held-input column.
    typedef typename Model::Output Output; ///< Fixed Eigen measurement column.
    typedef Eigen::Matrix<Real,States,Outputs> Gain; ///< Fixed Eigen innovation gain.
    /// @brief Construct an unconfigured observer with zero estimate.
    FixedDiscreteObserver() noexcept : model_(),configured_(false) {
        fixed_eigen_detail::zero(gain_);fixed_eigen_detail::zero(state_);
    }
    /// @brief Install a model, gain and initial estimate together.
    /// @param model Finite fixed model with positive sample period.
    /// @param gain Finite supplied gain mapping measurement residual to state.
    /// @param initial Finite node k estimate.
    /// @return Success, invalid configuration, or invalid input.
    embedded::Status configure(const Model& model,const Gain& gain,const State& initial) noexcept {
        const embedded::Status valid=validate_fixed_model(model);if (!embedded::succeeded(valid))return valid;
        if (!fixed_eigen_detail::finite(gain))return embedded::Status::invalid_configuration;
        if (!fixed_eigen_detail::finite(initial))return embedded::Status::invalid_input;
        fixed_eigen_detail::copy(model_.A,model.A);fixed_eigen_detail::copy(model_.B,model.B);
        fixed_eigen_detail::copy(model_.C,model.C);fixed_eigen_detail::copy(model_.D,model.D);
        model_.sample_time=model.sample_time;
        fixed_eigen_detail::copy(gain_,gain);state_=initial;configured_=true;return embedded::Status::ok;
    }
    /// @brief Replace the estimate while preserving fixed model and gain.
    /// @param initial Finite replacement estimate.
    /// @return Success, not configured, or invalid input.
    embedded::Status reset(const State& initial) noexcept {
        if (!configured_)return embedded::Status::not_configured;
        if (!fixed_eigen_detail::finite(initial))return embedded::Status::invalid_input;
        state_=initial;return embedded::Status::ok;
    }
    /// @brief Compute the next estimate using input/measurement at the start node.
    /// @param input Finite held input on interval k and at the measurement time.
    /// @param measurement Finite output measured at node k.
    /// @param next Estimate at node k+1, written only on success.
    /// @return Success, not configured, invalid input, or numerical failure.
    embedded::Status step(const Input& input,const Output& measurement,State& next) noexcept {
        if (!configured_)return embedded::Status::not_configured;
        if (!fixed_eigen_detail::finite(input)||!fixed_eigen_detail::finite(measurement))return embedded::Status::invalid_input;
        State result;Output predicted,innovation;
        if (!fixed_eigen_detail::affine(model_.C,state_,model_.D,input,predicted)||
            !fixed_eigen_detail::affine(model_.A,state_,model_.B,input,result))return embedded::Status::numerical_failure;
        if (!fixed_eigen_detail::subtract_column<Real,Outputs>::run(innovation,measurement,predicted))
            return embedded::Status::numerical_failure;
        fixed_eigen_detail::add_product<Real,States,Outputs>::run(result,gain_,innovation);
        if (!fixed_eigen_detail::finite(result))return embedded::Status::numerical_failure;
        state_=result;next=result;return embedded::Status::ok;
    }
    /// @return True when valid fixed configuration has been installed.
    bool configured() const noexcept {return configured_;}
    /// @return Current state estimate until the next successful mutation.
    const State& state() const noexcept {return state_;}
  private:
    Model model_;
    Gain gain_;
    State state_;
    bool configured_;
};

/// @brief Affine fixed-size state feedback u=feedforward-K*(state-reference).
/// @details Uses genuine native Eigen matrix-vector product and a local result;
/// does not choose gain, clamp, actuate or certify closed-loop stability. Finite
/// intermediate range loss can be refused, and no exact cancellation replay.
/// @tparam Real Native scalar.
/// @tparam States Positive state dimension.
/// @tparam Inputs Nonnegative command dimension.
/// @param gain Finite caller-selected feedback gain with Inputs rows.
/// @param state Finite measured/estimated state.
/// @param reference Finite state reference in the same coordinates.
/// @param feedforward Finite command-space feedforward.
/// @param command New command, changed only on success.
/// @return Success, invalid input, or numerical failure.
template<class Real,int States,int Inputs>
inline embedded::Status fixed_state_feedback(const Eigen::Matrix<Real,Inputs,States>& gain,
                                              const Eigen::Matrix<Real,States,1>& state,
                                              const Eigen::Matrix<Real,States,1>& reference,
                                              const Eigen::Matrix<Real,Inputs,1>& feedforward,
                                              Eigen::Matrix<Real,Inputs,1>& command) noexcept {
    static_assert(States>0&&Inputs>=0,"Fixed feedback dimensions outside their mathematical domain");
    if (!fixed_eigen_detail::finite(gain)||!fixed_eigen_detail::finite(state)||
        !fixed_eigen_detail::finite(reference)||!fixed_eigen_detail::finite(feedforward))return embedded::Status::invalid_input;
    if (Inputs==0)return embedded::Status::ok; // Empty command, no unnecessary arithmetic.
    Eigen::Matrix<Real,States,1> error;
    // Sign is reference - state, so the positive product adds -K*(state-reference).
    if (!fixed_eigen_detail::subtract_column<Real,States>::run(error,reference,state))
        return embedded::Status::numerical_failure;
    Eigen::Matrix<Real,Inputs,1> result;fixed_eigen_detail::copy(result,feedforward);
    fixed_eigen_detail::add_product<Real,Inputs,States>::run(result,gain,error);
    if (!fixed_eigen_detail::finite(result))return embedded::Status::numerical_failure;
    fixed_eigen_detail::copy(command,result);return embedded::Status::ok;
}

} } // namespace control_library::arduino_profile
