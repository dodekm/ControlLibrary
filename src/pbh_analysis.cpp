#include <control_library/pbh_analysis.hpp>

#include "quadratic_cost_accumulator.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <optional>
#include <vector>
#include <stdexcept>

namespace control_library {
namespace {
using Index = Eigen::Index;
using Complex = std::complex<double>;
using CM = Eigen::MatrixXcd;
constexpr double eps = std::numeric_limits<double>::epsilon();

struct BinaryMatrix {
    Matrix value;
    int exponent = 0;
};

// Scaling the two column/row blocks separately is an invertible operation
// and prevents input/output units alone from determining numerical rank.
BinaryMatrix normalize(const Matrix& a) {
    BinaryMatrix result{a, 0};
    if (a.size() == 0)
        return result;
    std::frexp(a.cwiseAbs().maxCoeff(), &result.exponent);
    for (Index i = 0; i < a.size(); ++i) {
        double scaled = std::scalbn(a.data()[i], -result.exponent);
        if (std::scalbn(scaled, result.exponent) != a.data()[i])
            throw std::overflow_error("PBH normalization would discard represented data");
        result.value.data()[i] = scaled;
    }
    return result;
}

struct Spectrum {
    CM t;
    CM u;
    double screen = 0.0;
    bool exact_triangular = false;
};

Spectrum spectrum(const Matrix& a) {
    const Index n = a.rows();
    if (a.isUpperTriangular(0.0) || a.isLowerTriangular(0.0))
        return {a.cast<Complex>(), CM::Identity(n, n), 0.0, true};
    const Eigen::ComplexSchur<Matrix> schur(a);
    if (schur.info() != Eigen::Success || !schur.matrixT().allFinite() ||
            !schur.matrixU().allFinite())
        throw std::runtime_error("PBH Schur reduction failed");
    const auto& t = schur.matrixT();
    const auto& u = schur.matrixU();
    const double scale = a.stableNorm();
    const double defect = (a.cast<Complex>()*u - u*t).stableNorm();
    const double ortho = (u.adjoint()*u - CM::Identity(n,n)).stableNorm();
    const double limit = 256.0 * eps * static_cast<double>(n);
    if (!(defect <= limit*scale && ortho <= limit))
        throw std::runtime_error("PBH Schur reduction lost accuracy");
    // These are numerical screens, not general eigenvalue sensitivity bounds
    // for highly nonnormal systems.
    return {t, u, defect + 8.0*eps*static_cast<double>(n)*scale, false};
}

Complex original_pole(Complex p, int exponent) {
    Complex result(std::scalbn(p.real(), exponent), std::scalbn(p.imag(), exponent));
    if (!std::isfinite(result.real()) || !std::isfinite(result.imag()))
        throw std::overflow_error("PBH eigenvalue outside numerical range");
    return result;
}

PBHStability real_pole_stability(double pole, bool discrete) {
    const bool stable=discrete ? std::abs(pole)<1.0 : pole<0.0;
    return stable ? PBHStability::strictly_stable : PBHStability::not_strictly_stable;
}

PBHStability stability(Complex lambda, int exponent, const Spectrum& s, bool discrete) {
    if (s.exact_triangular) {
        // Real triangular A has its exact original diagonal as spectrum,
        // including representably stable poles arbitrarily near the boundary.
        const double real = original_pole(lambda, exponent).real();
        return real_pole_stability(real,discrete);
    }
    const double value = discrete ? std::hypot(lambda.real(),lambda.imag()) : lambda.real();
    // Keep the entire screen in normalized units. A tiny A may make the
    // normalized unit-circle radius infinite; then every finite mode is inside.
    const double boundary = discrete ? std::scalbn(1.0, -exponent) : 0.0;
    if (value + s.screen < boundary)
        return PBHStability::strictly_stable;
    if (value - s.screen > boundary)
        return PBHStability::not_strictly_stable;
    return PBHStability::unresolved;
}

// An all-stable computed dense spectrum can contradict the exact stability
// signs of its original real 2x2 coefficients. These are necessary and
// sufficient global signs for this *size*, not a way to identify which
// computed Schur pole lies on the wrong side of a defective boundary.
bool strictly_stable_two_state(const Matrix& a,bool discrete) {
    const double x=a(0,0),y=a(0,1),z=a(1,0),w=a(1,1);
    using Sum=detail::QuadraticCostAccumulator;
    if(!discrete) {
        if(!(x<-w))return false; // exact sign of trace, no overflowing sum
        const double p=x*w,q=y*z;
        // Monotone rounding preserves strict ordering of distinct rounded
        // products; equal products (including overflow) require exact replay.
        if(p>q)return true;
        if(p<q)return false;
        Sum det;
        det.add(Sum::split(x),Sum::split(w),1.,false);
        det.add(Sum::split(y),Sum::split(z),-1.,false);
        return det.finish_scaled().fraction>0.;
    }
    const double peak=std::max({std::abs(x),std::abs(y),std::abs(z),std::abs(w)});
    // A strict row or column contraction implies strict Schur stability.
    if(peak<1.&&((std::abs(x)+std::abs(y)<1.&&std::abs(z)+std::abs(w)<1.)||
                 (std::abs(x)+std::abs(z)<1.&&std::abs(y)+std::abs(w)<1.)))return true;
    if(peak<=0x1p400) {
        // Conservative sign filter for the three Jury expressions. This
        // does not change the strict boundary: ambiguous comparisons use
        // exact original represented coefficients.
        const double p=x*w,q=y*z,det=p-q,tr=x+w;
        const double guard=64.*eps*(1.+std::abs(x)+std::abs(w)+std::abs(p)+std::abs(q));
        const double first=(1.-tr)+det,second=(1.+tr)+det,third=1.-det;
        if(first>guard&&second>guard&&third>guard)return true;
        if(first<-guard||second<-guard||third<-guard)return false;
    }
    const auto one=Sum::split(1.),sx=Sum::split(x),sy=Sum::split(y),sz=Sum::split(z),sw=Sum::split(w);
    const auto positive=[&](double trace_sign,double determinant_sign) {
        Sum value;value.add(one,one,1.,false);
        if(trace_sign!=0.){value.add(sx,one,trace_sign,false);value.add(sw,one,trace_sign,false);}
        value.add(sx,sw,determinant_sign,false);value.add(sy,sz,-determinant_sign,false);
        return value.finish_scaled().fraction>0.;
    };
    return positive(-1.,1.)&&positive(1.,1.)&&positive(0.,-1.);
}

struct ModalRank {
    Index rank = 0;
    double ratio = 0.0;
};

ModalRank modal_rank(const CM& pbh, double tolerance) {
    const Eigen::JacobiSVD<CM> svd(pbh, 0);
    if (svd.info() != Eigen::Success || !svd.singularValues().allFinite())
        throw std::runtime_error("PBH singular value decomposition failed");
    const auto& singular = svd.singularValues();
    if (singular(0) == 0.0)
        return {};
    ModalRank result;
    for (Index i=0; i<singular.size(); ++i)
        if (singular(i)/singular(0) > tolerance)
            ++result.rank;
    result.ratio = singular(singular.size()-1)/singular(0);
    return result;
}

void aggregate(PBHConclusion& result, PBHStability state, bool full_rank) {
    if (full_rank || state == PBHStability::strictly_stable)
        return;
    if (state == PBHStability::not_strictly_stable)
        result = PBHConclusion::violated;
    else if (result == PBHConclusion::satisfied)
        result = PBHConclusion::inconclusive;
}

// Independent orthogonal reachable-subspace staircase. Unlike a modal PBH
// SVD at a perturbed defective eigenvalue, this works with invariant ranges
// of the original A and B. Each new orthonormal block is expanded into the
// current complement; no long powers [B, AB, A^2B, ...] are formed.
struct Staircase {
    Index dimension{};
    Matrix complement_dynamics;
    double projection_screen{};
};

Staircase reachable_staircase(const Matrix& a, const Matrix& b, double tolerance) {
    const Index n = a.rows();
    if (b.size() == 0 || b.isZero(0.0))
        return {0, a, 0.0};
    const Eigen::JacobiSVD<Matrix> initial(b, Eigen::ComputeFullU);
    if (initial.info() != Eigen::Success || !initial.singularValues().allFinite() ||
            !initial.matrixU().allFinite())
        throw std::runtime_error("PBH initial staircase decomposition failed");
    const auto& singular = initial.singularValues();
    Index rank = 0;
    for (Index j = 0; j < singular.size(); ++j)
        if (singular(j) > tolerance*singular(0))
            ++rank;
    Matrix q = initial.matrixU();
    const double a_norm = a.stableNorm();
    const double threshold = tolerance*a_norm;
    Index latest = rank;
    while (rank < n && latest > 0) {
        const Matrix innovation = q.rightCols(n-rank).transpose()*a*q.middleCols(rank-latest,latest);
        const Eigen::JacobiSVD<Matrix> svd(innovation, Eigen::ComputeFullU);
        if (svd.info() != Eigen::Success || !svd.singularValues().allFinite() || !svd.matrixU().allFinite())
            throw std::runtime_error("PBH orthogonal staircase decomposition failed");
        latest = 0;
        for (Index j = 0; j < svd.singularValues().size(); ++j)
            if (svd.singularValues()(j)>threshold)
                ++latest;
        if (latest > 0) {
            // Rotate the complete orthogonal complement, including the
            // directions not selected by this block's numerical rank.
            q.rightCols(n-rank) = (q.rightCols(n-rank)*svd.matrixU()).eval();
            rank += latest;
        }
    }
    const double roundoff = eps*256.0*static_cast<double>(n);
    if (!q.allFinite() || !((q.transpose()*q-Matrix::Identity(n,n)).stableNorm()<=roundoff))
        throw std::runtime_error("PBH staircase lost orthogonality");
    if (rank == n)
        return {rank, Matrix(0,0), 0.0};
    const auto complement = q.rightCols(n-rank);
    const double coupling = rank == 0 ? 0.0 : (complement.transpose()*a*q.leftCols(rank)).stableNorm();
    const double input_defect = (complement.transpose()*b).stableNorm();
    const double allowed = roundoff + tolerance*static_cast<double>(n);
    if (!(coupling <= allowed*a_norm && input_defect <= allowed*b.stableNorm()))
        throw std::runtime_error("PBH staircase subspace is not numerically invariant or misses the input range");
    return {rank, complement.transpose()*a*complement,
            coupling + roundoff*a_norm};
}

PBHConclusion hidden_conclusion(const Staircase& space, const Spectrum& original,
                               int exponent, bool discrete, bool all_stable) {
    if (space.complement_dynamics.rows()==0 || all_stable)
        return PBHConclusion::satisfied;
    // A completely unreachable/unobservable system has exactly the original
    // spectrum; otherwise incorporate the numerical projection scale into
    // the boundary screen, including for a triangular reduced matrix.
    Spectrum reduced = space.dimension == 0 ? original : spectrum(space.complement_dynamics);
    if (space.dimension != 0) {
        reduced.exact_triangular = false;
        reduced.screen += space.projection_screen;
    }
    PBHConclusion conclusion = PBHConclusion::satisfied;
    for (Index j=0; j<reduced.t.rows(); ++j)
        aggregate(conclusion, stability(reduced.t(j,j), exponent, reduced, discrete), false);
    return conclusion;
}

PBHConclusion combine(PBHConclusion modal, PBHConclusion subspace) {
    if (modal == subspace)
        return modal;
    // A contradiction between two numerical tests must never silently become
    // a success. If one test found a definite violation and the other is
    // merely unresolved, retain the available numerical violation evidence.
    if ((modal == PBHConclusion::violated && subspace == PBHConclusion::inconclusive) ||
        (subspace == PBHConclusion::violated && modal == PBHConclusion::inconclusive))
        return PBHConclusion::violated;
    return PBHConclusion::inconclusive;
}

// Exactly diagonal A and separated port supports give orthogonal rows of
// each PBH matrix. Their singular values are row norms, even if an invertible
// common block scale cannot be represented in binary64. Keep the magnitude
// exponent until the relative rank has been determined.
struct ModalMagnitude {
    double fraction{};
    int exponent{};
};

ModalMagnitude modal_magnitude(double value,int exponent=0) {
    if(value==0.0)return {};
    int shift=0;
    const double fraction=std::frexp(value,&shift);
    return {fraction,exponent+shift};
}

bool magnitude_less(ModalMagnitude a,ModalMagnitude b) {
    if(a.fraction==0.0 || b.fraction==0.0)return a.fraction<b.fraction;
    return a.exponent<b.exponent || (a.exponent==b.exponent && a.fraction<b.fraction);
}

ModalMagnitude magnitude_hypot(ModalMagnitude a,ModalMagnitude b) {
    if(a.fraction==0.0)return b;
    if(b.fraction==0.0)return a;
    if(a.exponent<b.exponent)std::swap(a,b);
    return modal_magnitude(std::hypot(a.fraction,std::scalbn(b.fraction,b.exponent-a.exponent)),
                           a.exponent);
}

ModalMagnitude scaled_pole_distance(double a,double b,int exponent) {
    const double distance=std::abs(a-b);
    if(std::isfinite(distance))return modal_magnitude(distance,-exponent);
    // Opposite-sign finite poles can have an overflowing difference. Their
    // absolute magnitudes add safely in normalized state units.
    auto x=modal_magnitude(std::abs(a),-exponent);
    auto y=modal_magnitude(std::abs(b),-exponent);
    if(x.exponent<y.exponent)std::swap(x,y);
    return modal_magnitude(x.fraction+std::scalbn(y.fraction,y.exponent-x.exponent),x.exponent);
}

bool above_modal_cutoff(ModalMagnitude value,ModalMagnitude largest,double tolerance) {
    if(value.fraction==0.0 || largest.fraction==0.0 || tolerance>=1.0)return false;
    if(tolerance==0.0)return true;
    const auto relative=modal_magnitude(tolerance);
    const int exponent=largest.exponent+relative.exponent;
    const auto threshold=modal_magnitude(largest.fraction*relative.fraction,exponent);
    if(magnitude_less(threshold,value))return true;
    if(magnitude_less(value,threshold))return false;
    // A rounded product may tie a represented row norm. Compare the
    // original mantissas in a normal range before resolving that tie;
    // this retains the strict mathematical greater-than cutoff.
    return std::fma(-largest.fraction,relative.fraction,
                    std::scalbn(value.fraction,value.exponent-exponent))>0.0;
}

struct PortRowNorm {
    double scale{},squares{};

    void add(double absolute) {
        if(absolute>scale) {
            const double ratio=scale/absolute;
            squares=1.0+squares*ratio*ratio;
            scale=absolute;
        } else {
            const double ratio=absolute/scale;
            squares+=ratio*ratio;
        }
    }

    ModalMagnitude magnitude(int exponent) const {
        const auto factor=modal_magnitude(scale,-exponent);
        return modal_magnitude(factor.fraction*std::sqrt(squares),factor.exponent);
    }
};

// Each column of these state-by-port matrices may support at most one
// state. Several distinct ports may support the same state. Test exact
// zeros, not a threshold: shared support needs the general SVD path.
template<class Derived>
std::optional<std::vector<ModalMagnitude>>
separated_port_norms(const Eigen::MatrixBase<Derived>& ports) {
    std::vector<PortRowNorm> rows(static_cast<std::size_t>(ports.rows()));
    double largest=0.0;
    for(Index j=0;j<ports.cols();++j) {
        Index owner=-1;
        for(Index i=0;i<ports.rows();++i) {
            const double absolute=std::abs(ports(i,j));
            if(absolute==0.0)continue;
            if(owner!=-1)return std::nullopt;
            owner=i;
            rows[static_cast<std::size_t>(i)].add(absolute);
            largest=std::max(largest,absolute);
        }
    }
    int exponent=0;
    std::frexp(largest,&exponent);
    std::vector<ModalMagnitude> norms;
    norms.reserve(rows.size());
    for(const auto& row:rows)norms.push_back(row.magnitude(exponent));
    return norms;
}

ModalMagnitude largest_magnitude(const std::vector<ModalMagnitude>& values) {
    return *std::max_element(values.begin(),values.end(),magnitude_less);
}

ModalRank separated_modal_rank(const std::vector<ModalMagnitude>& singular,double tolerance) {
    const auto largest=largest_magnitude(singular);
    if(largest.fraction==0.0)return {};
    const auto smallest=*std::min_element(singular.begin(),singular.end(),magnitude_less);
    ModalRank result;
    for(const auto& magnitude:singular)
        if(above_modal_cutoff(magnitude,largest,tolerance))++result.rank;
    result.ratio=std::scalbn(smallest.fraction/largest.fraction,smallest.exponent-largest.exponent);
    return result;
}

struct CoordinateSubspace {
    Index dimension{};
    PBHConclusion conclusion=PBHConclusion::satisfied;
};

// Independent reachable/observable range check. The initial SVD range is
// the selected coordinate axes, and diagonal A leaves that range invariant.
// No projection roundoff is incurred in its exact coordinate complement.
CoordinateSubspace separated_subspace(const Matrix& a,
    const std::vector<ModalMagnitude>& norms,double tolerance,bool discrete) {
    const auto largest=largest_magnitude(norms);
    CoordinateSubspace space;
    for(Index i=0;i<a.rows();++i) {
        if(above_modal_cutoff(norms[static_cast<std::size_t>(i)],largest,tolerance))
            ++space.dimension;
        else
            aggregate(space.conclusion,real_pole_stability(a(i,i),discrete),false);
    }
    return space;
}

void analyze_separated_diagonal(const Matrix& a,const std::vector<ModalMagnitude>& input,
    const std::vector<ModalMagnitude>& output,bool discrete,PBHAnalysisResult& result) {
    const Index n=a.rows();
    int exponent=0;
    std::frexp(a.diagonal().cwiseAbs().maxCoeff(),&exponent);
    std::vector<ModalMagnitude> cr(static_cast<std::size_t>(n)),ob(static_cast<std::size_t>(n));
    for(Index j=0;j<n;++j) {
        const double lambda=a(j,j);
        PBHMode mode;
        mode.pole=Complex(lambda,0.0);
        mode.stability=real_pole_stability(lambda,discrete);
        // Repeated original eigenvalues have exactly the same PBH matrix.
        Index earlier=0;
        while(earlier<j && a(earlier,earlier)!=lambda)++earlier;
        if(earlier<j) {
            mode=result.modes[static_cast<std::size_t>(earlier)];
        } else {
            for(Index i=0;i<n;++i) {
                const auto k=static_cast<std::size_t>(i);
                const auto distance=scaled_pole_distance(lambda,a(i,i),exponent);
                cr[k]=magnitude_hypot(distance,input[k]);
                ob[k]=magnitude_hypot(distance,output[k]);
            }
            const auto ranks_cr=separated_modal_rank(cr,result.controllability_relative_tolerance);
            const auto ranks_ob=separated_modal_rank(ob,result.observability_relative_tolerance);
            mode.controllability_rank=ranks_cr.rank;
            mode.observability_rank=ranks_ob.rank;
            mode.controllability_smallest_ratio=ranks_cr.ratio;
            mode.observability_smallest_ratio=ranks_ob.ratio;
        }
        const bool reachable=mode.controllability_rank==n,observed=mode.observability_rank==n;
        result.controllable=result.controllable && reachable;
        result.observable=result.observable && observed;
        aggregate(result.modal_stabilizability,mode.stability,reachable);
        aggregate(result.modal_detectability,mode.stability,observed);
        result.modes.push_back(mode);
    }
    const auto reach=separated_subspace(a,input,result.controllability_relative_tolerance,discrete);
    const auto observe=separated_subspace(a,output,result.observability_relative_tolerance,discrete);
    result.reachable_subspace_dimension=reach.dimension;
    result.observable_subspace_dimension=observe.dimension;
    result.controllable=result.controllable && reach.dimension==n;
    result.observable=result.observable && observe.dimension==n;
    result.subspace_stabilizability=reach.conclusion;
    result.subspace_detectability=observe.conclusion;
    result.stabilizability=combine(result.modal_stabilizability,result.subspace_stabilizability);
    result.detectability=combine(result.modal_detectability,result.subspace_detectability);
}

PBHAnalysisResult analyze(const Matrix& a, const Matrix& b, const Matrix& c,
                          double tolerance, bool discrete) {
    if (!std::isfinite(tolerance) || tolerance >= 1.0)
        throw std::invalid_argument("PBH relative rank tolerance must be finite and less than one");
    const Index n = a.rows(), m = b.cols(), p = c.rows();
    // These dimensions can be empty, but the state dimension is always positive.
    if (m > std::numeric_limits<Index>::max()-n || p > std::numeric_limits<Index>::max()-n)
        throw std::overflow_error("PBH matrix dimension exceeds numerical index range");
    PBHAnalysisResult result;
    result.modes.reserve(static_cast<std::size_t>(n));
    result.controllability_relative_tolerance = tolerance < 0.0 ? 64.0*eps*static_cast<double>(n+m) : tolerance;
    result.observability_relative_tolerance = tolerance < 0.0 ? 64.0*eps*static_cast<double>(n+p) : tolerance;
    result.controllable = result.observable = true;
    result.modal_stabilizability = result.modal_detectability = PBHConclusion::satisfied;
    if(a.isDiagonal(0.0)) {
        const auto input=separated_port_norms(b);
        if(input) {
            const auto output=separated_port_norms(c.transpose());
            if(output) {
                analyze_separated_diagonal(a,*input,*output,discrete,result);
                return result;
            }
        }
    }
    const auto as = normalize(a), bs = normalize(b), cs = normalize(c);
    const auto spec = spectrum(as.value);
    bool all_stable = true;

    // Work in the backward-checked Schur basis so lambda exactly matches
    // a diagonal entry of T. An eigenvalue approximation evaluated on the
    // original A could introduce a spurious nonzero last singular value.
    CM pc(n,n+m), po(n,n+p);
    if (m != 0)
        pc.rightCols(m) = spec.u.adjoint()*bs.value.cast<Complex>();
    if (p != 0)
        po.rightCols(p) = (cs.value.cast<Complex>()*spec.u).transpose();
    CM shifted(n,n);
    for (Index j = 0; j < n; ++j) {
        const Complex lambda = spec.t(j,j);
        PBHMode mode;
        mode.pole = original_pole(lambda, as.exponent);
        mode.stability = stability(lambda, as.exponent, spec, discrete);
        // Repeated exactly equal Schur eigenvalues share identical PBH tests.
        Index earlier=0;
        while (earlier < j && spec.t(earlier,earlier) != lambda)
            ++earlier;
        if (earlier < j) {
            mode = result.modes[static_cast<std::size_t>(earlier)];
        } else {
            shifted = -spec.t;
            shifted.diagonal().array() += lambda;
            pc.leftCols(n) = shifted;
            po.leftCols(n) = shifted.transpose();
            const auto cr = modal_rank(pc, result.controllability_relative_tolerance);
            const auto ob = modal_rank(po, result.observability_relative_tolerance);
            mode.controllability_rank = cr.rank;
            mode.observability_rank = ob.rank;
            mode.controllability_smallest_ratio = cr.ratio;
            mode.observability_smallest_ratio = ob.ratio;
        }
        const bool reachable = mode.controllability_rank == n;
        const bool observed = mode.observability_rank == n;
        result.controllable = result.controllable && reachable;
        result.observable = result.observable && observed;
        all_stable = all_stable && mode.stability == PBHStability::strictly_stable;
        aggregate(result.modal_stabilizability, mode.stability, reachable);
        aggregate(result.modal_detectability, mode.stability, observed);
        result.modes.push_back(mode);
    }
    // Keep every rank, pole estimate and diagnostic ratio. Only if both
    // computed poles are called stable but the exact original *global*
    // two-state signs disagree do we withdraw the unsupported per-mode
    // stability attribution. Neither a rank-full port nor a consistently
    // classified (including numerically unresolved) spectrum is weakened.
    const bool contradictory_spectrum=n==2&&!spec.exact_triangular&&all_stable&&
                                      !strictly_stable_two_state(a,discrete);
    if(contradictory_spectrum) {
        all_stable=false;
        result.modal_stabilizability=result.modal_detectability=PBHConclusion::satisfied;
        for(auto& mode:result.modes) {
            mode.stability=PBHStability::unresolved;
            aggregate(result.modal_stabilizability,mode.stability,mode.controllability_rank==n);
            aggregate(result.modal_detectability,mode.stability,mode.observability_rank==n);
        }
    }

    // Independently inspect the reachable and observable subspaces. This
    // catches spurious modal rank caused by eigenvalue splitting in dense
    // defective/near-defective systems without raising a global tolerance.
    const auto reach = reachable_staircase(as.value, bs.value, result.controllability_relative_tolerance);
    const auto observe = reachable_staircase(as.value.transpose().eval(), cs.value.transpose().eval(),
                                              result.observability_relative_tolerance);
    result.reachable_subspace_dimension = reach.dimension;
    result.observable_subspace_dimension = observe.dimension;
    result.controllable = result.controllable && reach.dimension == n;
    result.observable = result.observable && observe.dimension == n;
    const auto checked_hidden=[&](const Staircase& space) {
        if(contradictory_spectrum&&space.dimension==0) {
            // Completely hidden dynamics are the original represented A.
            // The exact sign contradiction proves at least one hidden
            // pole is not strictly stable, without naming that pole.
            return PBHConclusion::violated;
        }
        const auto conclusion=hidden_conclusion(space,spec,as.exponent,discrete,all_stable);
        if(contradictory_spectrum&&space.dimension<n&&conclusion==PBHConclusion::satisfied) {
            // With a partially hidden subspace we cannot allocate the
            // original unstable mode to a perturbed numerical spectrum.
            // Keep definite numerical violation evidence, not an
            // unsupported positive stability conclusion.
            return PBHConclusion::inconclusive;
        }
        return conclusion;
    };
    result.subspace_stabilizability = checked_hidden(reach);
    result.subspace_detectability = checked_hidden(observe);
    result.stabilizability = combine(result.modal_stabilizability, result.subspace_stabilizability);
    result.detectability = combine(result.modal_detectability, result.subspace_detectability);
    return result;
}
} // namespace

PBHAnalysisResult analyze_pbh(const ContinuousStateSpace& model, double relative_tolerance) {
    validate(model);
    return analyze(model.A, model.B, model.C, relative_tolerance, false);
}
PBHAnalysisResult analyze_pbh(const DiscreteStateSpace& model, double relative_tolerance) {
    validate(model);
    return analyze(model.A, model.B, model.C, relative_tolerance, true);
}
} // namespace control_library
