#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace inkling_history {
// Candidate anchors must be at least sixteen positions behind the current
// pending token. Every continuation is already committed by the target.
class Index {
    struct Key {
        std::array<uint32_t,4> tokens;
        bool operator==(const Key& b) const noexcept { return tokens == b.tokens; }
    };
    struct Hash {
        size_t operator()(const Key& k) const noexcept {
            uint64_t h=1469598103934665603ULL;
            for (uint32_t id:k.tokens) h=(h^id)*1099511628211ULL;
            return size_t(h);
        }
    };
    std::unordered_map<Key,int,Hash> newest;
    std::vector<int> previous;
    int next=3;
    static Key key(const uint32_t* p){return {{p[0],p[1],p[2],p[3]}};}
public:
    void reset(){newest.clear();previous.clear();next=3;}
    void update(const std::vector<uint32_t>& committed){
        const int pos=int(committed.size());
        previous.resize(pos,-1);
        while(next<pos-16){
            const Key k=key(committed.data()+next-3);
            auto entry=newest.try_emplace(k,next);
            if(!entry.second){previous[next]=entry.first->second;entry.first->second=next;}
            ++next;
        }
    }
    int extend(const std::vector<uint32_t>& committed,uint32_t pending,uint32_t* out,int used,int limit) const {
        const int pos=int(committed.size());
        if(pos<47 || used!=7 || limit<=used || limit>15)return used;
        std::array<uint32_t,55> context;
        std::copy_n(committed.end()-47,47,context.begin());context[47]=pending;
        std::copy_n(out,used,context.begin()+48);
        const auto first=newest.find(key(context.data()+context.size()-4));
        if(first==newest.end())return used;
        int longest=0,n=0,follow[128],picked=0,ballot=0;
        const int extra=limit-used;
        for(int e=first->second,tries=0;e>=0 && tries<128;e=previous[e],++tries){
            int len=4;
            while(len<int(context.size()) && e>=len && committed[e-len]==context[context.size()-1-len])++len;
            if(len<longest)continue;
            if(len>longest){longest=len;n=0;ballot=0;}
            const int a=e+1;
            follow[n++]=a;
            if(ballot==0){picked=a;ballot=1;}
            else if(std::equal(committed.begin()+picked,committed.begin()+picked+extra,committed.begin()+a))++ballot;
            else --ballot;
        }
        if(!ballot)return used;
        int votes=0;
        for(int j=0;j<n;++j)votes+=std::equal(committed.begin()+picked,committed.begin()+picked+extra,committed.begin()+follow[j]);
        if(votes*2<=n)return used;
        std::copy_n(committed.begin()+picked,extra,out+used);
        return limit;
    }
};
}
