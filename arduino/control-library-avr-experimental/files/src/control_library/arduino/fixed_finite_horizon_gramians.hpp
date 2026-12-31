/// @file
/// @brief Direct fixed-size Eigen finite-horizon discrete state Gramians.
/// @ingroup cl_modeling
#pragma once
#include <control_library/arduino/fixed_state_space.hpp>

namespace control_library { namespace arduino_profile {

/// @cond CONTROL_LIBRARY_EIGEN_GRAMIAN_INTERNAL
namespace fixed_gramian_detail {
// Preserve represented symmetry. Do not repair a negative computed diagonal
// or claim that nonnegative diagonals certify positive semidefiniteness.
template<class R,int N>
inline bool symmetrize(Eigen::Matrix<R,N,N>& x) noexcept {
    if (!fixed_eigen_detail::finite(x))return false;
    for (int col=0;col<N;++col) {
        if (x(col,col)<R(0))return false;
        for (int row=col+1;row<N;++row) {
            const R a=x(row,col),b=x(col,row);
            R average=a;
            if (a!=b) {
                // Prefer add-then-halve for tiny operands; split only if the
                // magnitude of their ordinary addition is not representable.
                R sum;
                if (embedded::detail::checked_sum(a,b,sum))average=R(.5)*sum;
                else if (!embedded::detail::checked_sum(R(.5)*a,R(.5)*b,average))return false;
            }
            x(row,col)=average;x(col,row)=average;
        }
    }
    return true;
}
// Skip the Eigen product evaluator for a zero-channel matrix. Also avoid
// evaluating even a finite enormous A when the requested seed is exactly zero.
template<class R,int N,int M,bool HasChannels=(M>0)>
struct reach_seed;
template<class R,int N,int M> struct reach_seed<R,N,M,true> {
    static bool run(const Eigen::Matrix<R,N,M>& B,Eigen::Matrix<R,N,N>& seed,bool& nonzero) noexcept {
        nonzero=false;
        for (int col=0;col<M;++col)for (int row=0;row<N;++row)if (B(row,col)!=R(0))nonzero=true;
        if (!nonzero){fixed_eigen_detail::zero(seed);return true;}
        seed.noalias() = B*B.transpose();
        if (!symmetrize(seed))return false;
        // A nonzero raw row has strictly positive exact squared norm. If
        // that complete native norm vanished, fail rather than report zero
        // reachability or allow a later large A to amplify a missing term.
        for (int row=0;row<N;++row)if (seed(row,row)==R(0))
            for (int col=0;col<M;++col)if (B(row,col)!=R(0))return false;
        return true;
    }
};
template<class R,int N,int M> struct reach_seed<R,N,M,false> {
    static bool run(const Eigen::Matrix<R,N,M>&,Eigen::Matrix<R,N,N>& seed,bool& nonzero) noexcept {
        fixed_eigen_detail::zero(seed);nonzero=false;return true;
    }
};
template<class R,int N,int P,bool HasChannels=(P>0)>
struct observe_seed;
template<class R,int N,int P> struct observe_seed<R,N,P,true> {
    static bool run(const Eigen::Matrix<R,P,N>& C,Eigen::Matrix<R,N,N>& seed,bool& nonzero) noexcept {
        nonzero=false;
        for (int col=0;col<N;++col)for (int row=0;row<P;++row)if (C(row,col)!=R(0))nonzero=true;
        if (!nonzero){fixed_eigen_detail::zero(seed);return true;}
        seed.noalias() = C.transpose()*C;
        if (!symmetrize(seed))return false;
        for (int col=0;col<N;++col)if (seed(col,col)==R(0))
            for (int row=0;row<P;++row)if (C(row,col)!=R(0))return false;
        return true;
    }
};
template<class R,int N,int P> struct observe_seed<R,N,P,false> {
    static bool run(const Eigen::Matrix<R,P,N>&,Eigen::Matrix<R,N,N>& seed,bool& nonzero) noexcept {
        fixed_eigen_detail::zero(seed);nonzero=false;return true;
    }
};
template<class R,int N,bool Observability> struct congruence;
template<class R,int N> struct congruence<R,N,false> {
    static bool run(const Eigen::Matrix<R,N,N>& A,Eigen::Matrix<R,N,N>& G,Eigen::Matrix<R,N,N>& work) noexcept {
        work.noalias() = A*G;
        if (!fixed_eigen_detail::finite(work))return false;
        G.noalias() = work*A.transpose();
        return fixed_eigen_detail::finite(G);
    }
};
template<class R,int N> struct congruence<R,N,true> {
    static bool run(const Eigen::Matrix<R,N,N>& A,Eigen::Matrix<R,N,N>& G,Eigen::Matrix<R,N,N>& work) noexcept {
        work.noalias() = A.transpose()*G;
        if (!fixed_eigen_detail::finite(work))return false;
        G.noalias() = work*A;
        return fixed_eigen_detail::finite(G);
    }
};
template<class R,int N,bool Observability>
inline bool recurrence(const Eigen::Matrix<R,N,N>& A,const Eigen::Matrix<R,N,N>& seed,int64_t samples,
                       Eigen::Matrix<R,N,N>& result) noexcept {
    result=seed;
    // result and work are independent, noalias promises hold at both stages.
    // result is private and can be changed even on a failed intermediate.
    Eigen::Matrix<R,N,N> work;
    for (int64_t k=1;k<samples;++k) {
        if (!congruence<R,N,Observability>::run(A,result,work))return false;
        result+=seed;
        if (!symmetrize(result))return false;
    }
    return true;
}
} // namespace fixed_gramian_detail
/// @endcond

/// @brief Direct finite-horizon reachability Gramian in original state units.
/// @details W[0]=0, W[k+1]=A*W[k]*A^T+B*B^T. Uses actual Eigen fixed-size
/// products and at most three explicit N-by-N scalar work matrices, outside
/// the supplied model/result; upstream evaluator workspace is target-specific.
/// Linear work in horizon. A zero horizon or exactly zero raw B returns zero
/// without forming powers, even for an unstable finite A. Direct feedthrough
/// does not enter the state Gramian. No rank/stability/PSD certificate; output
/// is represented symmetric, not a square-root factor. Native intermediate
/// range failure is reported, not an arbitrary-scale exact calculation.
/// @tparam Real Native float or double scalar.
/// @tparam States Positive compile-time state dimension.
/// @tparam Inputs Nonnegative compile-time input dimension.
/// @tparam Outputs Nonnegative compile-time output dimension.
/// @param model Finite discrete model with positive nominal sample period.
/// @param samples Nonnegative integer horizon, including zero.
/// @param gramian New fixed-size Gramian written only on success (may alias A).
/// @return Success, invalid configuration/input, or numerical failure.
template<class Real,int States,int Inputs,int Outputs>
inline embedded::Status fixed_reachability_gramian(const FixedDiscreteStateSpace<Real,States,Inputs,Outputs>& model,
                                                    int64_t samples,Eigen::Matrix<Real,States,States>& gramian) noexcept {
    const embedded::Status valid=validate_fixed_model(model);if (!embedded::succeeded(valid))return valid;
    if (samples<0)return embedded::Status::invalid_input;
    Eigen::Matrix<Real,States,States> seed,result;
    if (!samples){fixed_eigen_detail::zero(result);gramian=result;return embedded::Status::ok;}
    bool nonzero;
    if (!fixed_gramian_detail::reach_seed<Real,States,Inputs>::run(model.B,seed,nonzero))return embedded::Status::numerical_failure;
    if (!nonzero){gramian=seed;return embedded::Status::ok;}
    if (!fixed_gramian_detail::recurrence<Real,States,false>(model.A,seed,samples,result))return embedded::Status::numerical_failure;
    gramian=result;return embedded::Status::ok;
}

/// @brief Direct finite-horizon observability Gramian in original state units.
/// @details W[0]=0, W[k+1]=A^T*W[k]*A+C^T*C. Same fixed memory, linear horizon
/// and numerical limits as fixed_reachability_gramian; zero horizon or exactly
/// zero raw C returns zero. This is a sample sum without a time integral or
/// stability/rank/PSD claim. Direct feedthrough does not enter the state Gramian.
/// @tparam Real Native float or double scalar.
/// @tparam States Positive compile-time state dimension.
/// @tparam Inputs Nonnegative compile-time input dimension.
/// @tparam Outputs Nonnegative compile-time output dimension.
/// @param model Finite discrete model with positive nominal sample period.
/// @param samples Nonnegative integer horizon, including zero.
/// @param gramian New fixed-size Gramian written only on success (may alias A).
/// @return Success, invalid configuration/input, or numerical failure.
template<class Real,int States,int Inputs,int Outputs>
inline embedded::Status fixed_observability_gramian(const FixedDiscreteStateSpace<Real,States,Inputs,Outputs>& model,
                                                    int64_t samples,Eigen::Matrix<Real,States,States>& gramian) noexcept {
    const embedded::Status valid=validate_fixed_model(model);if (!embedded::succeeded(valid))return valid;
    if (samples<0)return embedded::Status::invalid_input;
    Eigen::Matrix<Real,States,States> seed,result;
    if (!samples){fixed_eigen_detail::zero(result);gramian=result;return embedded::Status::ok;}
    bool nonzero;
    if (!fixed_gramian_detail::observe_seed<Real,States,Outputs>::run(model.C,seed,nonzero))return embedded::Status::numerical_failure;
    if (!nonzero){gramian=seed;return embedded::Status::ok;}
    if (!fixed_gramian_detail::recurrence<Real,States,true>(model.A,seed,samples,result))return embedded::Status::numerical_failure;
    gramian=result;return embedded::Status::ok;
}

} } // namespace control_library::arduino_profile
