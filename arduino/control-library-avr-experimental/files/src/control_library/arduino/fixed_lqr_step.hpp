/// @file
/// @brief Fixed-size Eigen discrete finite-horizon LQR backward regulation step.
/// @ingroup cl_control
#pragma once
#include <control_library/arduino/fixed_finite_horizon_gramians.hpp>
// The provider restores the user's Arduino macro environment after Core/LU.
// This extra genuine Eigen module must see the same protected parse boundary.
#if defined(ARDUINO)
#pragma push_macro("min")
#pragma push_macro("max")
#pragma push_macro("abs")
#pragma push_macro("round")
#pragma push_macro("F")
#pragma push_macro("B0")
#pragma push_macro("B1")
#pragma push_macro("A0")
#pragma push_macro("A1")
#undef min
#undef max
#undef abs
#undef round
#undef F
#undef B0
#undef B1
#undef A0
#undef A1
#endif
#include <Eigen/Cholesky>
#if defined(ARDUINO)
#pragma pop_macro("A1")
#pragma pop_macro("A0")
#pragma pop_macro("B1")
#pragma pop_macro("B0")
#pragma pop_macro("F")
#pragma pop_macro("round")
#pragma pop_macro("abs")
#pragma pop_macro("max")
#pragma pop_macro("min")
#endif

namespace control_library { namespace arduino_profile {

/// @brief One pure-regulation discrete Riccati step with supplied next value.
/// @tparam Real Native float or double scalar.
/// @tparam States Positive compile-time state dimension.
/// @tparam Inputs Nonnegative compile-time control dimension.
template<class Real,int States,int Inputs> struct FixedLqrStepResult {
    static_assert(States>0&&Inputs>=0,"Invalid fixed LQR dimensions");
    Eigen::Matrix<Real,Inputs,States> gain; ///< Gain K for u=-K*x, empty for an autonomous stage.
    Eigen::Matrix<Real,States,States> value; ///< Current symmetric numerical quadratic value matrix.
    Real relative_policy_residual; ///< maxabs(S*K-T)/max(maxabs(S*K),maxabs(T)); zero for coincident zero matrices.
    Real relative_residual_tolerance; ///< Actual nonnegative acceptance threshold for the native policy residual.
    /// @brief Initialize all numeric fields to zero, not a success sentinel.
    FixedLqrStepResult() noexcept : relative_policy_residual(Real(0)),relative_residual_tolerance(Real(0)) {
        fixed_eigen_detail::zero(gain);fixed_eigen_detail::zero(value);
    }
};

/// @cond CONTROL_LIBRARY_EIGEN_LQR_INTERNAL
namespace fixed_lqr_detail {
template<class R,int N,bool Nonempty=(N>0)> struct weights;
template<class R,int N> struct weights<R,N,true> {
    typedef Eigen::Matrix<R,N,N> Matrix;
    static bool basic(const Matrix& x,bool strict) noexcept {
        if (!fixed_eigen_detail::finite(x))return false;
        for (int col=0;col<N;++col) {
            if (strict ? !(x(col,col)>R(0)) : x(col,col)<R(0))return false;
            for (int row=col+1;row<N;++row)if (x(row,col)!=x(col,row))return false;
        }
        return true;
    }
    static bool semidefinite(const Matrix& x) {
        Eigen::LDLT<Matrix> factor(x);
        if (factor.info()!=Eigen::Success||!factor.isPositive()||!fixed_eigen_detail::finite(factor.matrixLDLT()))return false;
        for(int i=0;i<N;++i)if (factor.vectorD()(i)<R(0))return false;
        return true;
    }
    static bool definite(const Matrix& x) {
        Eigen::LLT<Matrix> factor(x);
        if (factor.info()!=Eigen::Success||!fixed_eigen_detail::finite(factor.matrixLLT()))return false;
        for(int i=0;i<N;++i)if (!(factor.matrixLLT()(i,i)>R(0)))return false;
        return true;
    }
};
template<class R,int N> struct weights<R,N,false> {
    static bool basic(const Eigen::Matrix<R,N,N>&,bool) noexcept {return true;}
    static bool semidefinite(const Eigen::Matrix<R,N,N>&) {return true;}
    static bool definite(const Eigen::Matrix<R,N,N>&) {return true;}
};
template<class R,int Rows,int Cols>
inline R maxabs(const Eigen::Matrix<R,Rows,Cols>& mat) noexcept {
    R peak=R(0);
    for(int col=0;col<Cols;++col)for(int row=0;row<Rows;++row) {
        const R v=embedded::detail::magnitude(mat(row,col));if(v>peak)peak=v;
    }
    return peak;
}
// Autonomous stages avoid instantiating empty LLT/solve/product evaluators.
template<class R,int N,int M,bool HasInput=(M>0)>struct regulated_step;
template<class R,int N,int M>struct regulated_step<R,N,M,true> {
    static bool run(const Eigen::Matrix<R,N,N>& A,const Eigen::Matrix<R,N,M>& B,
                    const Eigen::Matrix<R,N,N>& Q,const Eigen::Matrix<R,M,M>& Rw,
                    const Eigen::Matrix<R,N,N>& Pnext,FixedLqrStepResult<R,N,M>& result) {
        Eigen::Matrix<R,N,M> pb;pb.noalias()=Pnext*B;
        if (!fixed_eigen_detail::finite(pb))return false;
        Eigen::Matrix<R,M,M> S=Rw;S.noalias()+=B.transpose()*pb;
        if (!fixed_gramian_detail::symmetrize(S)||!weights<R,M>::basic(S,true))return false;
        Eigen::Matrix<R,N,N> work;work.noalias()=Pnext*A;
        if (!fixed_eigen_detail::finite(work))return false;
        Eigen::Matrix<R,M,N> T;T.noalias()=B.transpose()*work;
        if (!fixed_eigen_detail::finite(T))return false;
        {
            Eigen::LLT<Eigen::Matrix<R,M,M> > factor(S);
            if (factor.info()!=Eigen::Success||!fixed_eigen_detail::finite(factor.matrixLLT()))return false;
            for(int i=0;i<M;++i)if (!(factor.matrixLLT()(i,i)>R(0)))return false;
            result.gain=factor.solve(T);
        }
        if (!fixed_eigen_detail::finite(result.gain))return false;
        // Evaluate the native equation residual while S,T and K are available.
        Eigen::Matrix<R,M,N> check;check.noalias()=S*result.gain;
        if (!fixed_eigen_detail::finite(check))return false;
        const R tpeak=maxabs(T),cpeak=maxabs(check),scale=tpeak>cpeak?tpeak:cpeak;
        check-=T;if (!fixed_eigen_detail::finite(check))return false;
        const R error=maxabs(check);
        result.relative_policy_residual=scale>R(0)?error/scale:R(0);
        if (!embedded::detail::finite(result.relative_policy_residual)||
            result.relative_policy_residual>result.relative_residual_tolerance)return false;
        // Equivalent cost-to-go in completed-square/Joseph form, avoiding a
        // subtractive P update: Q + (A-BK)^T Pnext (A-BK) + K^T R K.
        Eigen::Matrix<R,N,N> closed=A;closed.noalias()-=B*result.gain;
        if (!fixed_eigen_detail::finite(closed))return false;
        work.noalias()=Pnext*closed;if (!fixed_eigen_detail::finite(work))return false;
        result.value=Q;result.value.noalias()+=closed.transpose()*work;
        if (!fixed_eigen_detail::finite(result.value))return false;
        check.noalias()=Rw*result.gain;if (!fixed_eigen_detail::finite(check))return false;
        result.value.noalias()+=result.gain.transpose()*check;
        return fixed_gramian_detail::symmetrize(result.value)&&weights<R,N>::semidefinite(result.value);
    }
};
template<class R,int N,int M>struct regulated_step<R,N,M,false> {
    static bool run(const Eigen::Matrix<R,N,N>& A,const Eigen::Matrix<R,N,M>&,
                    const Eigen::Matrix<R,N,N>& Q,const Eigen::Matrix<R,M,M>&,
                    const Eigen::Matrix<R,N,N>& Pnext,FixedLqrStepResult<R,N,M>& result) {
        Eigen::Matrix<R,N,N> work;work.noalias()=Pnext*A;
        if (!fixed_eigen_detail::finite(work))return false;
        result.value=Q;result.value.noalias()+=A.transpose()*work;
        return fixed_gramian_detail::symmetrize(result.value)&&weights<R,N>::semidefinite(result.value);
    }
};
} // namespace fixed_lqr_detail
/// @endcond

/// @brief Evaluate a fixed-size native discrete LQR backward regulation step.
/// @details A pure regulation stage with cost x^T Q x + u^T R u, dynamics
/// x_next=A*x+B*u and quadratic next cost Pnext. Form S=R+B^T Pnext B,
/// T=B^T Pnext A, and solve S*K=T with genuine Eigen LLT. Value is computed
/// as Q+(A-BK)^T Pnext (A-BK)+K^T R K (mathematically equivalent to the
/// Riccati subtraction when the policy equation holds exactly). Numerically
/// check represented symmetry, nonnegative state-cost diagonals, positive
/// input-cost diagonals, native LDLT signs/finite factors, and policy equation
/// residual. These checks are not an exact PSD, optimality, stability or
/// physical certificate. No cross weight, affine term, tracking, constraints,
/// full stored horizon, or desktop exceptional-range replay in this method.
/// The zero-input case uses Q+A^T Pnext A and empty gain without a solve.
/// Native rounded arithmetic may fail on otherwise valid but difficult costs;
/// upstream Eigen allocator/assertion behavior remains a separate target gate.
/// @tparam Real Native float or double scalar.
/// @tparam States Positive state dimension.
/// @tparam Inputs Nonnegative input dimension.
/// @tparam Outputs Nonnegative output dimension (not used in state cost).
/// @param model Finite fixed discrete model and positive nominal period.
/// @param Q Finite symmetric caller-assumed PSD stage state weight.
/// @param Rw Finite symmetric caller-assumed positive definite stage control weight (empty for zero input).
/// @param Pnext Finite symmetric caller-assumed PSD next-step value weight.
/// @param relative_tolerance Finite policy residual threshold; any negative selects 64*epsilon*max(States,Inputs).
/// @param output Gain/value/residual written only after successful computation.
/// @return Success, invalid configuration/input, or numerical failure (unresolved factors/range/residual).
template<class Real,int States,int Inputs,int Outputs>
inline embedded::Status fixed_lqr_backward_step(const FixedDiscreteStateSpace<Real,States,Inputs,Outputs>& model,
                                                 const Eigen::Matrix<Real,States,States>& Q,
                                                 const Eigen::Matrix<Real,Inputs,Inputs>& Rw,
                                                 const Eigen::Matrix<Real,States,States>& Pnext,
                                                 Real relative_tolerance,FixedLqrStepResult<Real,States,Inputs>& output) {
    const embedded::Status valid=validate_fixed_model(model);if (!embedded::succeeded(valid))return valid;
    if (!embedded::detail::finite(relative_tolerance))return embedded::Status::invalid_input;
    if (!fixed_lqr_detail::weights<Real,States>::basic(Q,false)||
        !fixed_lqr_detail::weights<Real,States>::basic(Pnext,false)||
        !fixed_lqr_detail::weights<Real,Inputs>::basic(Rw,true))return embedded::Status::invalid_configuration;
    if (!fixed_lqr_detail::weights<Real,States>::semidefinite(Q)||
        !fixed_lqr_detail::weights<Real,States>::semidefinite(Pnext)||
        !fixed_lqr_detail::weights<Real,Inputs>::definite(Rw))return embedded::Status::numerical_failure;
    FixedLqrStepResult<Real,States,Inputs> trial;
    const int extent=States>Inputs?States:Inputs;
    trial.relative_residual_tolerance=relative_tolerance<Real(0)?Real(64)*Eigen::NumTraits<Real>::epsilon()*static_cast<Real>(extent):relative_tolerance;
    if (!embedded::detail::finite(trial.relative_residual_tolerance)||trial.relative_residual_tolerance<Real(0))return embedded::Status::numerical_failure;
    if (!fixed_lqr_detail::regulated_step<Real,States,Inputs>::run(model.A,model.B,Q,Rw,Pnext,trial))return embedded::Status::numerical_failure;
    // Avoid instantiating an Eigen assignment evaluator for empty gain storage.
    fixed_eigen_detail::copy(output.gain,trial.gain);output.value=trial.value;
    output.relative_policy_residual=trial.relative_policy_residual;output.relative_residual_tolerance=trial.relative_residual_tolerance;
    return embedded::Status::ok;
}

} } // namespace control_library::arduino_profile
