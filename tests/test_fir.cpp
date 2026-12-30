#include <control_library/fir.hpp>

#include <Eigen/Cholesky>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace control_library;
namespace {
using Index = Eigen::Index;
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template<class Exception=std::invalid_argument,class Fn>
void rejects(Fn fn) {
    try { fn(); } catch (const Exception&) { return; }
    throw std::runtime_error("FIR accepted invalid input");
}

// Truth is deliberately written as separately indexed convolution, not from
// the fitting/prediction helper's lag iterator.
Matrix direct_truth(const Matrix& u) {
    const Matrix G0=(Matrix(3,2)<<1,0, -.5,0, .125,0).finished();
    const Matrix G1=(Matrix(3,2)<<.5,0, .25,0, -.75,0).finished();
    const Matrix G2=(Matrix(3,2)<<-.25,2, .75,-1, .5,1.5).finished();
    const Matrix G3=(Matrix(3,2)<<.125,-.5, -.5,.25, .75,.75).finished();
    const Matrix G4=(Matrix(3,2)<<0,.3, 0,-.8, 0,-.25).finished();
    std::vector<Matrix> g={G0,G1,G2,G3,G4};
    Matrix y=Matrix::Zero(3,u.cols());
    for (Index k=0;k<u.cols();++k)
        for (Index lag=0;lag<=std::min<Index>(4,k);++lag)
            y.col(k)+=g[static_cast<std::size_t>(lag)]*u.col(k-lag);
    return y;
}

Matrix record(Index n, bool train) {
    Matrix u(2,n);
    for (Index k=0;k<n;++k) {
        u(0,k)=train ? std::sin(.029*k*k)+.2*std::cos(.51*k) : (k%9<3 ? 1.5 : -.25);
        u(1,k)=train ? std::cos(.043*k*k+.35) : (k%7==0 ? -1.7 : k%3*.13);
    }
    return u;
}

Matrix coefficient_truth() {
    return (Matrix(3,7)<<1,.5,-.25,.125,2,-.5,.3,
                         -.5,.25,.75,-.5,-1,.25,-.8,
                         .125,-.75,.5,.75,1.5,.75,-.25).finished();
}

Matrix independent_design(const Matrix& u) {
    Matrix x(u.cols()-4,7);
    for (Index k=4;k<u.cols();++k)
        x.row(k-4)<<u(0,k),u(0,k-1),u(0,k-2),u(0,k-3),u(1,k-2),u(1,k-3),u(1,k-4);
    return x;
}

void exact_mimo() {
    const FirStructure structure{{{4,0},{3,2}},.125};
    Matrix train=record(107,true), test=record(63,false);
    const Matrix y=direct_truth(train), expected=coefficient_truth();
    const auto fit=fit_fir(structure,train,y);
    check(fit.complete()&&fit.full_column_rank()&&fit.rank==7&&fit.penalized_rank==7&&fit.history==4,
          "Incorrect MIMO fit rank/history");
    check(fit.model.structure.sample_time==.125&&fit.model.coefficients.isApprox(expected,1e-12),"MIMO coefficient recovery");
    check(fit.residual.rows()==3&&fit.residual.cols()==103&&fit.residual.norm()<1e-11,"MIMO residual alignment");
    check(predict_fir(fit.model,test).isApprox(direct_truth(test).rightCols(59),1e-12),"MIMO held-out prediction");
    const Eigen::JacobiSVD<Matrix> reference(independent_design(train));
    check(fit.singular_values.isApprox(reference.singularValues(),1e-12),"Raw regressor singular values");
    const auto g=fir_markov_parameters(fit.model,30);
    check(g.size()==5&&g[0].rows()==3&&g[0].cols()==2&&g[0].col(1).isZero()&&g[1].col(1).isZero()&&g[4].col(0).isZero(),
          "Direct term and delayed gaps");
    Matrix replay=Matrix::Zero(3,test.cols());
    for (Index k=0;k<test.cols();++k) for (Index l=0;l<=std::min<Index>(4,k);++l)
        replay.col(k)+=g[static_cast<std::size_t>(l)]*test.col(k-l);
    check(replay.isApprox(direct_truth(test),1e-12),"Markov response reproduces complete independent convolution");
    rejects([&]{(void)fir_markov_parameters(fit.model,29);});
}

void regularized_oracle() {
    const FirStructure structure{{{4,0},{3,2}},1};
    const Matrix u=record(39,true);
    Matrix y=direct_truth(u);
    for (Index k=0;k<y.cols();++k) y.col(k).array()+=.13*std::cos(.8*k);
    const Matrix X=independent_design(u), Y=y.rightCols(X.rows()).transpose();
    for (Index order: {Index(1),Index(2)}) {
        FirFitOptions opts; opts.ridge=.17; opts.smoothness=.81; opts.difference_order=order;
        Matrix L=Matrix::Zero(7-2*order,7);
        Index row=0;
        for (Index i=0;i<4-order;++i,++row) {
            L(row,i)=1; L(row,i+1)=order==1?-1:-2; if(order==2)L(row,i+2)=1;
        }
        for (Index i=4;i<7-order;++i,++row) {
            L(row,i)=1; L(row,i+1)=order==1?-1:-2; if(order==2)L(row,i+2)=1;
        }
        // Independent, tiny well-conditioned normal-equation oracle for the
        // mathematical penalty, not the implementation's solution route.
        const Matrix normal=X.transpose()*X+opts.ridge*Matrix::Identity(7,7)+opts.smoothness*L.transpose()*L;
        const Matrix expected=normal.ldlt().solve(X.transpose()*Y).transpose();
        const auto fit=fit_fir(structure,u,y,opts);
        check(fit.complete()&&fit.model.coefficients.isApprox(expected,1e-12),"Penalty differs from independent quadratic optimum");
        check(fit.residual.isApprox((Y-X*expected.transpose()).transpose(),1e-12),"Penalized raw residual");
    }
    // Use a single impulse; each lag is independently observed with
    // alternating noise. The smooth true impulse response is affine in lag.
    const FirStructure single{{{12,0}},1};
    Matrix input=Matrix::Zero(1,24); input(0,11)=1;
    Matrix noisy=Matrix::Zero(2,24);
    Matrix true_c(2,12);
    for(Index l=0;l<12;++l) {
        true_c(0,l)=1+.1*l; true_c(1,l)=-.5+.04*l;
        noisy.col(11+l)=true_c.col(l)+(l%2?-.7:.7)*(Vector(2)<<1,-.82).finished();
    }
    const auto raw=fit_fir(single,input,noisy);
    FirFitOptions smooth; smooth.smoothness=25; smooth.difference_order=2;
    const auto fit=fit_fir(single,input,noisy,smooth);
    check(raw.complete()&&fit.complete()&&raw.rank==fit.rank&&raw.singular_values.isApprox(fit.singular_values,1e-13),
          "Smoothing must not fabricate rank or change raw diagnostics");
    Matrix fresh=Matrix::Zero(1,36); fresh(0,13)=-1.25; fresh(0,22)=.7; fresh(0,29)=.3;
    Matrix held=Matrix::Zero(2,36);
    for(Index k=0;k<36;++k) for(Index l=0;l<=std::min<Index>(k,11);++l) held.col(k)+=true_c.col(l)*fresh(0,k-l);
    const double base_error=(predict_fir(raw.model,fresh)-held.rightCols(25)).norm();
    const double smooth_error=(predict_fir(fit.model,fresh)-held.rightCols(25)).norm();
    std::cout << "Noisy-training clean-holdout norm: " << base_error << " -> " << smooth_error << '\n';
    check(smooth_error<.25*base_error,"Smooth FIR did not improve independent noisy-train/clean-holdout response");
}

void rank_and_degenerate_cases() {
    Matrix u(1,2);u<<1,2;
    Matrix y(2,2);y<<0,5,0,-10;
    FirStructure structure{{{2,0}},1};
    const auto minnorm=fit_fir(structure,u,y);
    const Matrix expected=(Matrix(2,2)<<2,1,-4,-2).finished();
    check(!minnorm.complete()&&minnorm.rank==1&&minnorm.penalized_rank==1&&minnorm.model.coefficients.isApprox(expected,1e-13),
          "Underdetermined minimum-norm FIR fit");
    FirFitOptions smooth;smooth.difference_order=1;smooth.smoothness=1;
    const auto cured=fit_fir(structure,u,y,smooth);
    const Matrix constant=(Matrix(2,2)<<5./3,5./3,-10./3,-10./3).finished();
    check(cured.complete()&&!cured.full_column_rank()&&cured.rank==1&&cured.penalized_rank==2&&
          cured.model.coefficients.isApprox(constant,1e-13),"Smoothness resolves penalized but not raw rank");
    // Separate input channels with one tap each must never be smoothed together.
    Matrix duplicates(2,8);duplicates.row(0).setOnes();duplicates.row(1).setOnes();
    Matrix data=Matrix::Constant(1,8,2);
    FirStructure split{{{1,0},{1,0}},1};
    const auto no_cross=fit_fir(split,duplicates,data,smooth);
    check(!no_cross.complete()&&no_cross.rank==1&&no_cross.penalized_rank==1,"Cross-input smoothing fabricated rank");
    FirFitOptions ridge;ridge.ridge=2;
    const auto ridge_fit=fit_fir(split,duplicates,data,ridge);
    check(ridge_fit.complete()&&ridge_fit.rank==1&&ridge_fit.penalized_rank==2&&
          ridge_fit.model.coefficients.isApprox(Matrix::Constant(1,2,16./18),1e-13),"Duplicate-channel ridge oracle");
    Matrix zero=Matrix::Zero(1,7), observed=Matrix::Constant(2,7,3);
    const auto absent=fit_fir(structure,zero,observed);
    check(!absent.complete()&&absent.rank==0&&absent.model.coefficients.isZero()&&
          absent.residual.isConstant(3),"Rank-zero fit/residual");
    check(fit_fir(structure,zero,observed,ridge).complete(),"Ridge makes zero-data penalty unique");
}

void scaling_and_constant_residual() {
    const FirStructure structure{{{4,0},{3,2}},1};
    const Matrix u=record(110,true), y=direct_truth(u), expected=coefficient_truth();
    for(int e: {-400,400}) {
        Matrix x=u.unaryExpr([e](double v){return std::scalbn(v,e);});
        Matrix data=y;
        for(Index j=0;j<data.rows();++j) {
            const int r=j==0?-450:(j==1?0:450);
            data.row(j)=data.row(j).unaryExpr([r](double v){return std::scalbn(v,r);});
        }
        auto fit=fit_fir(structure,x,data);
        check(fit.complete()&&fit.rank==7,"Scaled MIMO rank");
        for(Index j=0;j<data.rows();++j) {
            const int r=j==0?-450:(j==1?0:450);
            const auto back=fit.model.coefficients.row(j).unaryExpr([=](double v){return std::scalbn(v,e-r);}).eval();
            check(back.isApprox(expected.row(j),1e-12),"Independent input/output scales lost physical coefficients");
        }
    }
    // Unrelated huge measurements where the regressor is exactly zero must
    // not swamp the small informative observation in the orthogonal projection.
    Matrix x=Matrix::Zero(1,16), z=Matrix::Constant(1,16,1e300);
    x(0,7)=2; z(0,7)=2e-200;
    const auto clean=fit_fir(FirStructure{{{1,0}},1},x,z);
    check(clean.complete()&&std::abs(clean.model.coefficients(0,0)/1e-200-1)<1e-13&&clean.residual(0,0)==1e300,
          "Zero-row constant residual destroyed small informative signal");
    // The rank-one singular-mode component exceeds max-double; each physical
    // minimum-norm coefficient and all observations/predictions are finite.
    const auto large=fit_fir(FirStructure{{{1,0},{1,0}},1},Matrix::Constant(2,1,.5),Matrix::Constant(1,1,1.5e308));
    check(large.rank==1&&!large.complete()&&large.model.coefficients.allFinite()&&
          ((large.model.coefficients.array()/1.5e308-1).abs()<1e-13).all()&&std::abs(large.residual(0,0)/1.5e308)<1e-13,
          "Singular-mode scaling rejected representable physical coefficients");
    // A nonzero retained mathematical singular value is below the positive
    // binary64 representable range; never claim it alongside a reported zero.
    const double m=std::numeric_limits<double>::denorm_min();
    Matrix tiny(2,2);tiny<<m,m,m,2*m;
    FirFitOptions exact_rank;exact_rank.relative_rank_tolerance=0;
    rejects<std::runtime_error>([&]{(void)fit_fir(FirStructure{{{1,0},{1,0}},1},tiny,Matrix::Zero(1,2),exact_rank);});
}

void exact_prediction_range_and_cancellation() {
    const double largest=std::numeric_limits<double>::max();
    const double tiny=std::numeric_limits<double>::denorm_min();
    const auto predict_one=[](const Matrix& coefficients,const Matrix& input) {
        FirModel model{{{{coefficients.cols(),0}},1.},coefficients};
        return predict_fir(model,input)(0,0);
    };
    check(predict_one((Matrix(1,3)<<0x1p60,1.,-0x1p60).finished(),Matrix::Ones(1,3))==1.,
          "Large cancelling taps retain a one-unit contribution");
    check(predict_one((Matrix(1,3)<<largest,1.,-largest).finished(),Matrix::Constant(1,3,2.))==2.,
          "Individually overflowing products can cancel to a finite prediction");
    check(predict_one(Matrix::Constant(1,2,.5),Matrix::Constant(1,2,tiny))==tiny,
          "Two half-denormal products add before final rounding");
    check(predict_one(Matrix::Constant(1,2,-.5),Matrix::Constant(1,2,tiny))==-tiny,
          "The sign of a recovered subnormal prediction is retained");
    check(predict_one((Matrix(1,2)<<1.+0x1p-52,-1.).finished(),
                      (Matrix(1,2)<<1.,1.-0x1p-52).finished())==-0x1p-104,
          "Exact product reduction retains a difference of rounded products");
    check(predict_one((Matrix(1,3)<<1.,2.,3.).finished(),(Matrix(1,3)<<1.,2.,4.).finished())==11.,
          "Usable sample and recent-to-old tap order are unchanged");

    FirModel mixed{{{{1,0},{1,1},{1,0}},1.},(Matrix(3,3)<<0x1p60,1.,-0x1p60,2.,3.,4.,0.,0.,0.).finished()};
    Matrix input(3,3);input<<1,1,1,2,3,4,1,1,1;
    const Matrix prediction=predict_fir(mixed,input);
    Matrix expected(3,2);expected<<2,3,12,15,0,0;
    check(prediction==expected,"MIMO lag alignment preserves small exceptional and ordinary output rows");
    // A long zero history can be skipped only when no tap is active. The
    // same candidate must still recover a cancelling pulse at the last knot.
    Matrix sparse=Matrix::Zero(1,128);sparse.rightCols(3).setOnes();
    FirModel pulse{{{{3,0}},1.},(Matrix(1,3)<<0x1p60,1.,-0x1p60).finished()};
    Matrix pulse_output=predict_fir(pulse,sparse);
    check(pulse_output.leftCols(123).isZero(0.) && pulse_output(0,123)==0x1p60 &&
          pulse_output(0,124)==0x1p60 && pulse_output(0,125)==1.,
          "Sparse zero-history skip retains late active cancelling taps");
    Matrix delayed=Matrix::Zero(3,128);delayed(0,127)=1.;delayed(1,126)=3.;delayed(2,127)=1.;
    const Matrix delayed_output=predict_fir(mixed,delayed);
    check(delayed_output.leftCols(126).isZero(0.) && delayed_output(0,126)==3. &&
          delayed_output(1,126)==15. && delayed_output(2,126)==0.,
          "Sparse zero-history skip includes the declared delayed channel");
    check(predict_fir(mixed,Matrix::Zero(3,3)).isZero(0.),"Zero input remains exactly zero");
    mixed.coefficients.setZero();
    check(predict_fir(mixed,input).isZero(0.),"Zero coefficients remain exactly zero");

    FirModel too_large{{{{2,0}},1.},Matrix::Constant(1,2,largest)};
    rejects<std::runtime_error>([&]{(void)predict_fir(too_large,Matrix::Ones(1,2));});
    FirModel ordinary{{{{2,1}},1.},Matrix::Ones(1,2)};
    Matrix bad=Matrix::Ones(1,4);
    // All nonfinite inputs are still rejected, even if they precede the usable
    // prediction record. NaN-propagating bound scans must not hide a bad entry.
    bad(0,0)=std::numeric_limits<double>::quiet_NaN();
    rejects([&]{(void)predict_fir(ordinary,bad);});
    bad(0,0)=std::numeric_limits<double>::infinity();
    rejects([&]{(void)predict_fir(ordinary,bad);});
    bad.setOnes();ordinary.coefficients(0,0)=std::numeric_limits<double>::quiet_NaN();
    rejects([&]{(void)predict_fir(ordinary,bad);});
    ordinary.coefficients(0,0)=std::numeric_limits<double>::infinity();
    rejects([&]{(void)predict_fir(ordinary,bad);});
}

void exact_disjoint_extreme_fir_fit() {
    const FirStructure structure{{{1,0},{1,0}},1.};
    const auto run=[&](int exponent,double tolerance,int rank,bool extra_zero=false) {
        const Index samples=extra_zero?12:8;
        Matrix u=Matrix::Zero(2,samples);
        for(Index k=0;k<4;++k){u(0,2*k)=std::scalbn(1.,exponent);u(1,2*k+1)=std::scalbn(1.,-exponent);}
        Matrix y(2,samples);y.row(0)=2.*u.row(0)+3.*u.row(1);y.row(1)=-u.row(0)+.5*u.row(1);
        if(extra_zero)y.rightCols(4).setConstant(0x1p800);
        FirFitOptions options;options.relative_rank_tolerance=tolerance;
        const auto fit=fit_fir(structure,u,y,options);
        const double strong=std::scalbn(1.,exponent+1),weak=std::scalbn(1.,1-exponent);
        check(fit.rank==rank&&fit.penalized_rank==rank&&fit.complete()==(rank==2),"Physical FIR rank at explicit strict cutoff");
        check(fit.singular_values.size()==2 && fit.singular_values(0)==strong&&fit.singular_values(1)==weak,
              "Disjoint exact singular norms retain all four samples in each input");
        Matrix coefficients(2,2);coefficients<<2.,(rank==2?3.:0.),-1.,(rank==2?.5:0.);
        check(fit.model.coefficients==coefficients,"Independent physical coefficients, with truncated null coordinates");
        if(rank==2)check(fit.residual.leftCols(8).isZero(0.),"Exact independent multi-output residual");
        if(extra_zero)check((fit.residual.rightCols(4).array()==0x1p800).all(),"Unrelated constant zero-design residual retained");
    };
    run(500,0.,2);
    run(900,0.,2); // One global binary scale would lose the weak column entirely.
    run(500,1e-10,1);
    run(500,0x1p-1000,1); // Strict equality is not a retained singular direction.
    run(500,std::nextafter(0x1p-1000,0.),2);
    run(500,0.,2,true);

    Matrix u=Matrix::Zero(3,16);
    for(Index k=0;k<4;++k){u(0,2*k)=0x1p500;u(1,2*k+1)=0x1p-500;}
    Matrix y=2.*u.row(0)+3.*u.row(1);
    FirFitOptions exact;exact.relative_rank_tolerance=0.;
    const auto partial=fit_fir(FirStructure{{{1,0},{1,0},{1,0}},1.},u,y,exact);
    check(!partial.complete()&&partial.rank==2&&partial.penalized_rank==2&&
          partial.singular_values(2)==0.&&partial.model.coefficients(0,2)==0.&&partial.residual.isZero(0.),
          "An exactly zero column remains a rank defect, not a missing weak direction");

    // Prove support in the aligned design, not in unshifted input records.
    // Each weak delayed sample contributes at an odd usable sample index.
    Matrix delayed=Matrix::Zero(2,10);
    for(Index k=0;k<4;++k){delayed(0,2+2*k)=0x1p900;delayed(1,1+2*k)=0x1p-900;}
    Matrix target=Matrix::Zero(1,10);
    for(Index k=2;k<10;++k)target(0,k)=2.*delayed(0,k)+3.*delayed(1,k-2);
    const auto fit=fit_fir(FirStructure{{{1,0},{1,2}},1.},delayed,target,exact);
    check(fit.complete()&&fit.history==2&&fit.rank==2&&fit.model.coefficients(0,0)==2.&&
          fit.model.coefficients(0,1)==3.&&fit.residual.isZero(0.),"Exact delayed FIR support chronology");

    Matrix excessive=Matrix::Zero(2,8),z=Matrix::Zero(1,8);
    for(Index k=0;k<4;++k){excessive(0,2*k)=std::numeric_limits<double>::max();excessive(1,2*k+1)=0x1p-900;}
    rejects<std::runtime_error>([&]{(void)fit_fir(structure,excessive,z,exact);});
    excessive.row(0)*=0.; // Replace the large input with a finite-norm column.
    for(Index k=0;k<4;++k){excessive(0,2*k)=0x1p900;z(0,2*k+1)=0x1p900;}
    rejects<std::runtime_error>([&]{(void)fit_fir(structure,excessive,z,exact);});
}

void exact_ridge_dominating_all_fir_data() {
    const auto run=[](Index n,Index count,int xe,int ye,double ridge,double cutoff,double coefficient){
        FirStructure structure;structure.sample_time=1.;structure.inputs.assign(static_cast<std::size_t>(n),FirInput{1,0});
        Matrix u=Matrix::Zero(n,n*count),y=Matrix::Zero(2,n*count);
        for(Index i=0;i<n;++i)for(Index j=0;j<count;++j){const Index k=i+n*j;
            u(i,k)=std::scalbn(i%2?-1.:1.,xe);y(0,k)=std::scalbn(1.,ye);y(1,k)=-std::scalbn(1.,ye);}
        FirFitOptions options;options.ridge=ridge; options.relative_rank_tolerance=cutoff;
        Matrix expected(2,n);for(Index i=0;i<n;++i){expected(0,i)=i%2?-coefficient:coefficient;expected(1,i)=-expected(0,i);}
        const auto fit=fit_fir(structure,u,y,options);
        const double norm=std::sqrt(static_cast<double>(count))*std::scalbn(1.,xe);
        check(fit.complete()&&fit.rank==n&&fit.penalized_rank==n&&fit.singular_values.size()==n&&
            (fit.singular_values.array()==norm).all(),"Ridge dominating weak data preserves separate raw and penalized ranks");
        check((fit.model.coefficients.array()==expected.array()).all()&&
            (fit.residual.array()==(y-expected*u).array()).all(),"Ridge dominating weak data preserves original finite signed coefficients and residuals");
    };
    run(1,4,-600,1000,0x1p1000,0.,0x1p-598);
    run(2,4,-600,1000,0x1p1000,.5,0x1p-598);
    run(4,4,-600,1000,0x1p1000,0.,0x1p-598);
    run(1,1,-600,1000,0x1p1000,0.,0x1p-600);
    run(3,1,-600,1000,0x1p1000,0.,0x1p-600);
    run(2,4,-1000,-76,1.,0.,std::numeric_limits<double>::denorm_min());
    run(2,4,-1000,-79,1.,0.,0.);
    // With four x=2^-1000 and y=3*2^-77 observations, the nominal
    // quotient is 1.5 minsub, but the positive data squared norm makes
    // the true value strictly smaller and it must round to minsub.
    // Check both signs.
    {
        FirStructure scalar{{{1,0}},1.};Matrix x=Matrix::Constant(1,4,0x1p-1000),y(2,4);
        y.row(0).setConstant(3.*0x1p-77);y.row(1).setConstant(-3.*0x1p-77);
        FirFitOptions opts;opts.ridge=1.;opts.relative_rank_tolerance=0.;
        const auto r=fit_fir(scalar,x,y,opts);
        check(r.complete()&&r.model.coefficients(0,0)==std::numeric_limits<double>::denorm_min()&&
            r.model.coefficients(1,0)==-std::numeric_limits<double>::denorm_min(),"Dominating ridge keeps exact subnormal midpoint side");
    }
    {
        FirStructure scalar{{{1,0}},1.};Matrix x=Matrix::Constant(1,4,0x1p-1050),y=Matrix::Zero(2,4);
        y(0,0)=0x1p1000;y(0,1)=-0x1p946;y.row(1)=-y.row(0);
        FirFitOptions opts;opts.ridge=std::numeric_limits<double>::denorm_min();opts.relative_rank_tolerance=0.;
        const auto r=fit_fir(scalar,x,y,opts);
        check(r.complete()&&r.model.coefficients(0,0)==std::numeric_limits<double>::max()&&
            r.model.coefficients(1,0)==-std::numeric_limits<double>::max(),"Positive data norm puts true ridge quotient below overflow midpoint");
    }
    {
        FirStructure scalar{{{1,0}},1.};Matrix x=Matrix::Constant(1,4,0x1p-600),y=Matrix::Zero(1,4);
        y(0,0)=0x1p1000;y(0,1)=0x1p700;y(0,2)=-0x1p1000;
        FirFitOptions opts;opts.ridge=0x1p1000;opts.relative_rank_tolerance=0.;
        const auto r=fit_fir(scalar,x,y,opts);
        check(r.complete()&&r.model.coefficients(0,0)==0x1p-900,"Dominating ridge retains the signed cancelled data moment");
    }
    FirStructure structure{{{1,0},{1,0}},1.};Matrix u=Matrix::Zero(2,8),y=Matrix::Zero(1,8);
    for(Index j=0;j<4;++j){u(0,2*j)=0x1p-600;y(0,2*j)=0x1p1000;}
    FirFitOptions options;options.ridge=0x1p1000;options.relative_rank_tolerance=0.;
    auto fit=fit_fir(structure,u,y,options);
    check(fit.complete()&&fit.rank==1&&fit.penalized_rank==2&&fit.singular_values(1)==0.&&
          fit.model.coefficients(0,0)==0x1p-598&&fit.model.coefficients(0,1)==0.,"Dominating ridge resolves zero column without claiming raw identification");
    for(Index j=0;j<4;++j){u(0,2*j)=0x1p-1050;u(1,2*j+1)=0x1p-1050;y(0,2*j)=y(0,2*j+1)=0x1p1023;}
    options.ridge=std::numeric_limits<double>::denorm_min();bool threw=false;
    try{(void)fit_fir(structure,u,y,options);}catch(const std::runtime_error&){threw=true;}
    check(threw,"True unrepresentable ridge coefficient must not report zero success");
}

void exact_disjoint_extreme_fir_ridge() {
    const auto run = [](int exponent, double ridge, double tolerance, Index raw_rank,
                        Index penalized_rank, double weak, double weak_other,
                        bool extra_zero = false, bool zero_weak = false) {
        const Index n = extra_zero ? 3 : 2, samples = extra_zero ? 12 : 8;
        FirStructure structure;
        structure.inputs.assign(static_cast<std::size_t>(n), FirInput{1, 0});
        structure.sample_time = 1.0;
        Matrix u = Matrix::Zero(n, samples);
        for (Index k = 0; k < 4; ++k) {
            u(0, 2 * k) = std::scalbn(1.0, exponent);
            if (!zero_weak) u(1, 2 * k + 1) = std::scalbn(1.0, -exponent);
        }
        Matrix y(2, samples);
        y.row(0) = 2.0 * u.row(0) + 3.0 * u.row(1);
        y.row(1) = -u.row(0) + 0.5 * u.row(1);
        if (extra_zero) y.rightCols(4).setConstant(0x1p800);
        FirFitOptions options;
        options.ridge = ridge;
        options.relative_rank_tolerance = tolerance;
        const auto fit = fit_fir(structure, u, y, options);
        const double norm_strong = std::scalbn(1.0, exponent + 1);
        const double norm_weak = zero_weak ? 0.0 : std::scalbn(1.0, 1 - exponent);
        check(fit.rank == raw_rank && fit.penalized_rank == penalized_rank &&
                  fit.complete() == (penalized_rank == n) &&
                  fit.full_column_rank() == (raw_rank == n),
              "Independent ridge fit uses separate strict raw and penalized rank cutoffs");
        check(fit.singular_values.size() == n && fit.singular_values(0) == norm_strong &&
                  fit.singular_values(1) == norm_weak &&
                  (!extra_zero || fit.singular_values(2) == 0.0),
              "Ridge does not change physical unregularized singular norms");
        Matrix expected = Matrix::Zero(2, n);
        expected(0, 0) = 2.0;
        expected(1, 0) = -1.0;
        expected(0, 1) = weak;
        expected(1, 1) = weak_other;
        check(fit.model.coefficients == expected && fit.residual == y - expected * u,
              "Exact disjoint ridge coefficients and original-record residual");
    };
    // Weak squared norm is 2^-998, so a ridge of the same size halves
    // that coefficient while leaving the strong coefficient unchanged.
    run(500, 0x1p-998, 0.0, 2, 2, 1.5, .25);
    run(500, 0x1p-998, 0x1p-1000, 1, 2, 1.5, .25);
    run(500, 0x1p-998, 0x1p-999, 1, 1, 0.0, 0.0);
    // Raw squared norm is below binary64, but its ridge coefficient fits.
    run(900, 0x1p-1000, 0.0, 2, 2, 3 * 0x1p-798, 0x1p-799);
    run(500, 0x1p-998, 0.0, 2, 3, 1.5, .25, true);
    run(500, 0x1p-998, 0.0, 1, 2, 0.0, 0.0, false, true);
}

void validation() {
    FirStructure s{{{1,0}},1}; Matrix u=Matrix::Ones(1,10),y=Matrix::Ones(1,10);
    rejects([&]{(void)fit_fir(FirStructure{},u,y);});
    rejects([&]{(void)fit_fir(FirStructure{{{0,0}},1},u,y);});
    rejects([&]{(void)fit_fir(FirStructure{{{2,std::numeric_limits<Index>::max()}},1},u,y);});
    rejects([&]{(void)fit_fir(FirStructure{{{1,-1}},1},u,y);});
    rejects([&]{(void)fit_fir(FirStructure{{{1,10}},1},u,y);});
    rejects([&]{(void)fit_fir(s,u,y.leftCols(9));});
    FirFitOptions options;options.max_design_entries=9;
    rejects([&]{(void)fit_fir(s,u,y,options);});
    options.max_design_entries=100;options.difference_order=3;
    rejects([&]{(void)fit_fir(s,u,y,options);});
    options.difference_order=2;options.smoothness=-1;
    rejects([&]{(void)fit_fir(s,u,y,options);});
    y(0,0)=std::numeric_limits<double>::quiet_NaN();
    rejects([&]{(void)fit_fir(s,u,y);});
    FirModel invalid{s,Matrix::Zero(0,1)};
    rejects([&]{(void)predict_fir(invalid,u);});
    FirModel huge{{{{1,std::numeric_limits<Index>::max()}},1},Matrix::Ones(1,1)};
    rejects([&]{(void)fir_markov_parameters(huge);});
    FirModel overflowing{s,Matrix::Constant(1,1,std::numeric_limits<double>::max())};
    rejects<std::runtime_error>([&]{(void)predict_fir(overflowing,2*u);});
}
}
namespace {
void represented_cutoff_alias(){
    const FirStructure structure{{{1,0},{1,0}},1.};
    auto trial=[&](double small,double ridge,double t){
        const Index rows=small<.5?8:3;
        Matrix U=Matrix::Zero(2,rows),y=Matrix::Zero(1,rows);
        U.leftCols(3)<<1.,.25,0.,0.,0.,small;
        y.leftCols(3)<<2.,.5,3.*small;
        FirFitOptions o;o.ridge=ridge;o.relative_rank_tolerance=t;
        return fit_fir(structure,U,y,o);
    };
    constexpr double t=0x1.f0b6848d2af1cp-1;
    auto raw=trial(1.,0.,t);
    check(raw.complete()&&raw.rank==2&&raw.penalized_rank==2&&raw.model.coefficients(0,1)==3.,
          "Positive represented raw rank cutoff alias retains identifiable coefficient mode");
    auto above=trial(1.,0.,std::nextafter(t,1.));
    check(!above.complete()&&above.rank==1&&above.penalized_rank==1&&above.model.coefficients(0,1)==0.,
          "Adjacent truly excluded raw direction remains truncated");
    constexpr double ridge_t=0x1.f82ec882c0f9bp-1;
    auto ridge=trial(1.,1.,ridge_t);
    check(ridge.complete()&&ridge.rank==1&&ridge.penalized_rank==2&&
          std::abs(ridge.model.coefficients(0,1)-1.5)<2e-15,
          "Penalized cutoff alias restores coefficient without fabricating raw identifiability");
    auto extreme=trial(0x1p-600,0.,std::scalbn(t,-600));
    check(extreme.complete()&&extreme.rank==2&&extreme.penalized_rank==2&&extreme.model.coefficients(0,1)==3.&&extreme.residual.isZero(0.),
          "Disjoint extreme physical cutoff alias restores retained mode and exact fit");
    auto extreme_ridge=trial(0x1p-600,0x1p-1060,std::scalbn(t,-530));
    check(extreme_ridge.complete()&&extreme_ridge.rank==1&&extreme_ridge.penalized_rank==2&&
          extreme_ridge.model.coefficients(0,1)==3.*0x1p-140,
          "Disjoint ridge alias retains penalized coefficient with original exact quotient semantics");
    Matrix U=Matrix::Zero(2,5);U.row(0).head(4).setOnes();U(1,4)=1.;
    Matrix y(1,5);y<<2.,2.,2.,2.,3.;FirFitOptions o;o.relative_rank_tolerance=.5;
    auto tie=fit_fir(structure,U,y,o);
    check(!tie.complete()&&tie.rank==1&&tie.penalized_rank==1&&tie.model.coefficients(0,1)==0.,
          "True represented strict equality remains excluded");
}
}
namespace {
void blocked_prediction_reference(){
    // Odd output count, nonzero delays, non-dyadic coefficients and samples,
    // and several cache tiles. The reference traverses the old entire record
    // per tap, so every declared lag/product/order must match exactly.
    FirStructure structure{{{4,1},{5,0},{3,2}},1.};
    constexpr Index history=4,rows=20000;
    Matrix inputs(3,rows+history),coefficients(7,12);
    for(Index i=0;i<inputs.size();++i)inputs.data()[i]=.1+static_cast<double>(i%97)/101.;
    for(Index i=0;i<coefficients.size();++i)coefficients.data()[i]=.2+static_cast<double>(i%19)/31.;
    FirModel model{structure,coefficients};Matrix expected=Matrix::Zero(7,rows);Index term=0;
    for(Index j=0;j<inputs.rows();++j){const auto& ch=structure.inputs[static_cast<std::size_t>(j)];
        for(Index lag=0;lag<ch.taps;++lag,++term)
            expected.noalias()+=coefficients.col(term)*inputs.row(j).segment(history-ch.delay-lag,rows);
    }
    check(predict_fir(model,inputs)==expected,"Blocked FIR output matches original whole-record tap accumulation");
    // Exact cancellation of overflowing products and zero activity across
    // a tile boundary must still be inspected by the same exceptional path.
    FirStructure s{{{3,0},{3,0},{3,0}},1.};Matrix c=Matrix::Zero(3,9);
    const double H=0x1p700;c(0,0)=H;c(0,3)=-H;c(0,6)=1.;c(1,0)=-H;c(1,3)=H;c(1,6)=-2.;
    FirModel exceptional{s,c};Matrix u=Matrix::Zero(3,rows+2),truth=Matrix::Zero(3,rows);
    for(Index k:{Index(10879),Index(10880),Index(19999)}){
        u(0,k+2)=H;u(1,k+2)=H;u(2,k+2)=1.;truth(0,k)=1.;truth(1,k)=-2.;
    }
    check(predict_fir(exceptional,u)==truth,"Blocked FIR preserves exact overflow cancellation and zero activity across tiles");
    u(1,10880+2)=0.;rejects<std::runtime_error>([&]{(void)predict_fir(exceptional,u);});
}
}
int main() {
    blocked_prediction_reference();
    represented_cutoff_alias();
    exact_mimo(); regularized_oracle(); rank_and_degenerate_cases(); scaling_and_constant_residual(); exact_prediction_range_and_cancellation(); exact_disjoint_extreme_fir_fit(); exact_disjoint_extreme_fir_ridge(); exact_ridge_dominating_all_fir_data(); validation();
}
