#pragma once
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <time.h>

namespace {
struct SpiralHostTotals {
    struct Row { unsigned long calls=0, kept=0; double wall=0,cpu=0; };
    std::map<std::string,Row> rows;
    ~SpiralHostTotals(){
        for(const auto& item:rows){
            const auto& r=item.second;
            std::fprintf(stderr,"SPIRAL_HOST_TIMING %s calls=%lu kept=%lu wall_ms=%.9f cpu_ms=%.9f\n",
                         item.first.c_str(),r.calls,r.kept,r.wall*1000,r.cpu*1000);
        }
    }
};
static SpiralHostTotals& spiralHostTotals(){static thread_local SpiralHostTotals value;return value;}
static double spiralClock(clockid_t id){
    timespec value{};
    clock_gettime(id,&value);
    return double(value.tv_sec)+double(value.tv_nsec)*1e-9;
}
struct SpiralHostTimer {
    bool enabled;
    const char* label;
    double wall=0,cpu=0;
    explicit SpiralHostTimer(const char* name):label(name){
        static const bool active=[](){const char* p=std::getenv("SPIRAL_GPU_HOST_TIMING");return p && std::string(p)=="1";}();
        enabled=active;
        if(enabled){wall=spiralClock(CLOCK_MONOTONIC);cpu=spiralClock(CLOCK_THREAD_CPUTIME_ID);}
    }
    void next(const char* name){
        if(!enabled)return;
        double endWall=spiralClock(CLOCK_MONOTONIC),endCpu=spiralClock(CLOCK_THREAD_CPUTIME_ID);
        auto& row=spiralHostTotals().rows[label];
        if(++row.calls>50){++row.kept;row.wall+=endWall-wall;row.cpu+=endCpu-cpu;}
        label=name;
        wall=spiralClock(CLOCK_MONOTONIC);cpu=spiralClock(CLOCK_THREAD_CPUTIME_ID);
    }
    ~SpiralHostTimer(){if(enabled)next(label);}
};
}
