// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
namespace segment {
constexpr int rate=16000, frame=rate/100, window=5*rate;
// Look for a pause near the end of the window. Limit the cut to 4.4 s
// so even a recording ending just after the window leaves enough context.
// Without a pause use the lowest-energy 100 ms. Every sample belongs to
// exactly one segment, including samples on either side of a soft cut.
inline int cut(const int16_t *pcm){
    constexpr int first=135, last=440;
    int energy[last+6], peak=0, floor=32768;
    for(int i=0;i<=last+5;i++){
        int sum=0;
        for(int j=0;j<frame;j++)sum+=std::abs(int(pcm[i*frame+j]));
        energy[i]=sum/frame;
        peak=std::max(peak,energy[i]);
        floor=std::min(floor,energy[i]);
    }
    if(peak<3)return last*frame;
    int quiet=std::max(2,std::min(peak/10, std::max(peak/70,floor*2)));
    int best=-1,score=-1;
    for(int i=0;i<=last;){
        if(energy[i]>quiet){++i;continue;}
        int a=i;
        while(i<=last && energy[i]<=quiet)++i;
        int width=i-a, center=(a+i)/2;
        if(width<10 || center<first)continue;
        // A pause 100 ms longer outweighs moving the cut 1.5 s later.
        // This favors complete phrases over brief gaps inside a sentence.
        int weight=std::min(65,width)*15+center;
        if(weight>score){best=center;score=weight;}
    }
    if(best<0){
        int lowest=INT32_MAX;
        for(int i=260;i<=last;i++){
            int sum=0;
            for(int j=i-5;j<i+5;j++)sum+=energy[j];
            if(sum<=lowest){lowest=sum;best=i;}
        }
    }
    return best*frame;
}
}
