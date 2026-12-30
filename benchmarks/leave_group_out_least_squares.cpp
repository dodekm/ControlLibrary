#include <control_library/leave_group_out_least_squares.hpp>
#include <Eigen/QR>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace control_library;
int main(){
    constexpr Eigen::Index rows=2048,p=16,block=4,groups=rows/block;
    Matrix X(rows,p);Vector y(rows);std::vector<std::size_t> ids(static_cast<std::size_t>(rows));
    for(Eigen::Index i=0;i<rows;++i){const double t=static_cast<double>(i+1)/rows;
        y(i)=(.3+.6*t)*std::sin(.041*i)+.1*std::cos(.29*i)+.04*std::sin(.71*i);ids[static_cast<std::size_t>(i)]=static_cast<std::size_t>(i/block);
        for(Eigen::Index j=0;j<p;++j)X(i,j)=std::sin(3.14159265358979323846*t*(j+1))+.1*std::cos(.037*(i+2)*(j+1));}
    const auto direct=[&](){Vector pred(rows);
        for(Eigen::Index g=0;g<groups;++g){const Eigen::Index begin=g*block,end=begin+block;
            Matrix A(rows-block,p);Vector yy(rows-block);
            A.topRows(begin)=X.topRows(begin);A.bottomRows(rows-end)=X.bottomRows(rows-end);
            yy.head(begin)=y.head(begin);yy.tail(rows-end)=y.tail(rows-end);
            const Vector c=A.colPivHouseholderQr().solve(yy);pred.segment(begin,block)=X.middleRows(begin,block)*c;
        }return pred;};
    const Vector ref=direct();const double press=(y-ref).squaredNorm();
    const auto eval=[&](bool force){LeaveGroupOutOptions o;o.force_direct_refits=force;
        const auto z=cross_validate_leave_group_out(X,y,ids,o);
        if(!z.complete()||z.completed_predictions!=static_cast<std::size_t>(rows)||z.groups_attempted!=static_cast<std::size_t>(groups)||
            (z.predictions-ref).cwiseAbs().maxCoeff()>1e-9||std::abs(z.squared_error.value-press)>1e-8||
            std::abs(z.root_mean_squared_error.value-std::sqrt(press/rows))>1e-11)
            throw std::runtime_error("Grouped CV benchmark held-out reference mismatch");
        return z;};
    const auto fast=eval(false),cold=eval(true);constexpr int batches=5;std::vector<double> ft,ct,rt;
    const auto time=[&](int mode){const auto begin=std::chrono::steady_clock::now();
        if(mode==2){const auto d=direct();if((d-ref).cwiseAbs().maxCoeff()>1e-11)throw std::runtime_error("Changed reference inputs");}
        else{const auto z=eval(mode==1);const auto& baseline=mode==1?cold:fast;
            if(z.fast_folds!=baseline.fast_folds||z.direct_refits!=baseline.direct_refits)throw std::runtime_error("Changed refit route");}
        return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();};
    for(int k=0;k<batches;++k){if(k%2==0){ft.push_back(time(0));ct.push_back(time(1));rt.push_back(time(2));}
        else{rt.push_back(time(2));ct.push_back(time(1));ft.push_back(time(0));}}
    std::sort(ft.begin(),ft.end());std::sort(ct.begin(),ct.end());std::sort(rt.begin(),rt.end());
    std::cout<<std::setprecision(12)<<"Shared deletion ms "<<ft[batches/2]<<" Direct certified ms "<<ct[batches/2]<<" Independent QR ms "<<rt[batches/2]
        <<" certified/direct ratios "<<ct[batches/2]/ft[batches/2]<<'/'<<rt[batches/2]/ft[batches/2]
        <<" fast/refit folds "<<fast.fast_folds<<'/'<<fast.direct_refits<<" direct-only refits "<<cold.direct_refits
        <<" max prediction error auto/direct "<<(fast.predictions-ref).cwiseAbs().maxCoeff()<<'/'<<(cold.predictions-ref).cwiseAbs().maxCoeff()
        <<" PRESS checksum "<<fast.squared_error.value<<" reference "<<press<<'\n';
}
