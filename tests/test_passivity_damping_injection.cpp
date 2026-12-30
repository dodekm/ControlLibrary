#include <control_library/passivity_damping_injection.hpp>
#include "passivity_damping_reference.hpp"
#include <cfenv>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace control_library;
const char* current_case="validation";
unsigned checks=0;
void check(bool v,const char* why){++checks;if(!v)throw std::runtime_error(std::string(current_case)+": "+why);}
Matrix matrix(int n,int m,const std::vector<double>& x) {
    check(x.size()==static_cast<std::size_t>(n*m),"test fixture matrix shape");
    Matrix a(n,m);std::size_t k=0;
    for(int i=0;i<n;++i)for(int j=0;j<m;++j)a(i,j)=x[k++];
    return a;
}
Vector vector(const std::vector<double>& x) {
    Vector a(static_cast<Eigen::Index>(x.size()));
    for(Eigen::Index i=0;i<a.size();++i)a(i)=x[static_cast<std::size_t>(i)];
    return a;
}
void verify(const PassivityDampingResult& z,const PassivityFixture& f) {
    check(!z.unsupported_floating_environment,"supported arithmetic refused");
    check(z.has_candidate==f.candidate,"candidate flag");
    const auto status=f.status==0?NumericalStatus::success:
        f.status==1?NumericalStatus::tolerance_not_met:NumericalStatus::numerical_failure;
    check(z.status==status&&z.complete()==(status==NumericalStatus::success),"status/completion");
    check(z.exact_shaping_match==f.exact,"exact match flag");
    check(z.shaping_matched==f.matched,"bounded original matching flag");
    check(z.nonincreasing_energy==f.nonincrease,"exact nonpositive energy-rate sign");
    check(z.strictly_decreasing_energy==f.strict,"exact negative energy-rate sign");
    check(z.command.size()==static_cast<Eigen::Index>(f.command.size()),"command size");
    check(z.command.allFinite(),"nonfinite command");
    for(Eigen::Index i=0;i<z.command.size();++i)check(z.command(i)==f.command[static_cast<std::size_t>(i)],"exact rounded joint command");
    check(z.maximum_matching_defect.fraction==f.match_fraction&&z.maximum_matching_defect.exponent==f.match_exponent,"scaled original maximum matching defect");
    check(z.energy_rate.fraction==f.rate_fraction&&z.energy_rate.exponent==f.rate_exponent,"scaled exact-term rate");
    check(!z.message.empty(),"message");
}
template<class Call>void invalid(Call&& call) {
    bool thrown=false;try{(void)call();}catch(const std::invalid_argument&){thrown=true;}check(thrown,"invalid input not rejected");
}
void invalid_inputs(){
    const Matrix J=Matrix::Zero(1,1),G=Matrix::Ones(1,1);
    const Vector r=Vector::Ones(1),g=Vector::Ones(1),z=Vector::Zero(1),d=Vector::Ones(1);
    invalid([&]{return evaluate_passivity_damping_injection(Matrix(0,0),r,G,g,d);});
    invalid([&]{return evaluate_passivity_damping_injection(Matrix::Ones(1,1),r,G,g,d);});
    invalid([&]{return evaluate_passivity_damping_injection(J,-r,G,g,d);});
    invalid([&]{return evaluate_passivity_damping_injection(J,r,G,g,-d);});
    invalid([&]{return evaluate_passivity_damping_injection(J,r,Matrix(2,1),g,d);});
    invalid([&]{return evaluate_passivity_damping_injection(J,r,G,Vector(2),d);});
    invalid([&]{return evaluate_passivity_damping_injection(J,r,G,g,Vector(2),z,d);});
    invalid([&]{return evaluate_passivity_damping_injection(J,r,G,g,g,Vector(2),d);});
    invalid([&]{return evaluate_passivity_damping_injection(J,r,G,g,g,z,Vector(2));});
    invalid([&]{return evaluate_passivity_damping_injection(J,r,G,Vector::Constant(1,std::numeric_limits<double>::quiet_NaN()),d);});
    invalid([&]{return evaluate_passivity_damping_injection(J,r,Matrix::Constant(1,1,std::numeric_limits<double>::infinity()),g,d);});
    auto bad=PassivityDampingOptions{};bad.matching_relative_tolerance=1.;
    invalid([&]{return evaluate_passivity_damping_injection(J,r,G,g,g,z,d,bad);});
    bad={};bad.matching_absolute_tolerance=-1.;
    invalid([&]{return evaluate_passivity_damping_injection(J,r,G,g,g,z,d,bad);});
    bad={};bad.matching_relative_tolerance=std::numeric_limits<double>::quiet_NaN();
    invalid([&]{return evaluate_passivity_damping_injection(J,r,G,g,g,z,d,bad);});
    Matrix not_skew(2,2);not_skew<<0.,1.,-std::nextafter(1.,2.),0.;
    invalid([&]{return evaluate_passivity_damping_injection(not_skew,Vector::Ones(2),Matrix::Ones(2,1),Vector::Ones(2),d);});
    const auto f=evaluate_passivity_damping_injection(J,Vector::Zero(1),Matrix::Constant(1,1,std::numeric_limits<double>::denorm_min()),
        Vector::Constant(1,std::numeric_limits<double>::denorm_min()),d);
    check(!f.has_candidate&&f.status==NumericalStatus::numerical_failure&&f.command.size()==0,"pure convenience path rejects nonzero underflowed command");
}
}
int main(){
    try{
        unsigned n=0,candidate=0,success=0,unmatched=0,failures=0,pure=0,positive=0,exact=0,matched_positive=0;
        for(const auto& f:passivity_fixtures) {
            current_case=f.name;
            const Matrix J=matrix(f.n,f.n,f.J),G=matrix(f.n,f.m,f.G);
            const Vector r=vector(f.r),g=vector(f.g),gd=vector(f.gd),shape=vector(f.shape),d=vector(f.d);
            PassivityDampingOptions o;o.matching_absolute_tolerance=f.atol;o.matching_relative_tolerance=f.rtol;
            const auto v=evaluate_passivity_damping_injection(J,r,G,g,gd,shape,d,o);
            verify(v,f);++n;
            candidate+=v.has_candidate;success+=v.complete();unmatched+=v.status==NumericalStatus::tolerance_not_met;failures+=!v.has_candidate;
            exact+=v.exact_shaping_match;positive+=v.has_candidate&&!v.nonincreasing_energy;matched_positive+=v.has_candidate&&v.shaping_matched&&!v.nonincreasing_energy;
            if(f.pure){verify(evaluate_passivity_damping_injection(J,r,G,g,d),f);++pure;}
        }
        check(n==279&&candidate==236&&success==121&&unmatched==115&&failures==43&&pure==21&&positive==34&&exact==109&&matched_positive==5,"fixture summary");
        current_case="validation";invalid_inputs();
        std::cout<<"Passivity exact Fraction fixtures PASS "<<n<<" candidates="<<candidate<<" success="<<success<<" unmatched="<<unmatched
                 <<" range_failure="<<failures<<" pure_overload="<<pure<<" positive_rate="<<positive<<" exact_match="<<exact<<" bounded_match_positive_rate="<<matched_positive<<" checks="<<checks<<'\n';
        return 0;
    }catch(const std::exception& e){std::cerr<<"Passivity damping HOLD: "<<e.what()<<'\n';return 1;}
}
