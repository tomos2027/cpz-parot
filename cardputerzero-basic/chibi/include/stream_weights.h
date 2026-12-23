#pragma once
#include <cstdint>
#include <cstring>
#ifndef CHECK_PACK
#include "asr_data.h"
#endif
#ifdef CHIBI_CIRCLE
// CPZ BASIC port (Circle builds with -fno-exceptions): the rANS
// decoder reports failures through the stream_failed flag and a
// null return instead of throwing. Callers (recognizer loadPage,
// chibi::speak, yomi prepare/loadGroup) check the flag or the
// pointer once per page chain. Models are CRC-checked at load
// time, so these paths only fire on a corrupted card file.
#include <cstdio>
namespace streamed {
inline bool failed;
inline void reset_failed() { failed = false; }
inline bool has_failed() { return failed; }
#else
#include <stdexcept>
namespace streamed {
#endif
// One reader on the producer task. Expand directly into the current stage.
// rANS with 11 probability bits. Each page is covered by the startup CRC.
inline const uint8_t *base;
inline uint32_t table[2048];
inline uint32_t word(const uint8_t *p){uint32_t v;memcpy(&v,p,4);return v;}
inline unsigned length(const uint8_t *p){return word(p+4);}
inline const uint8_t *next(const uint8_t *p){return p+4+word(p);}
inline const uint8_t *decode(const uint8_t *p,void *dst,unsigned capacity){
#ifdef CHIBI_CIRCLE
    if(!p || !dst || failed){failed=true;return nullptr;}
#endif
    uint32_t n=length(p);
#ifdef CHIBI_CIRCLE
    if(n>capacity){failed=true;return nullptr;}
#else
    if(n>capacity)throw std::runtime_error("Page too large");
#endif
    auto end=next(p);
    p+=8;
    unsigned j=0;
    for(unsigned c=0;c<256;++c){
        unsigned f=p[0]+256*p[1];p+=2;
#ifdef CHIBI_CIRCLE
        if(j+f>2048){failed=true;return nullptr;}
#else
        if(j+f>2048) throw std::runtime_error("Frequency");
#endif
        for(unsigned k=0;k<f;k++)table[j++]=c|(f<<8)|(k<<20);
    }
#ifdef CHIBI_CIRCLE
    if(j!=2048){failed=true;return nullptr;}
#else
    if(j!=2048)throw std::runtime_error("Frequency sum");
#endif
    auto out=static_cast<uint8_t*>(dst);
    uint32_t x=word(p);p+=4;
    for(unsigned i=0;i<n;i++){
        uint32_t v=table[x&2047];
        out[i]=uint8_t(v);
        x=(x>>11)*((v>>8)&4095)+(v>>20);
        while(x<(1u<<23)){
#ifdef CHIBI_CIRCLE
            if(p==end){failed=true;return nullptr;}
#else
            if(p==end)throw std::runtime_error("End of page");
#endif
            x=(x<<8)|*p++;
        }
    }
#ifdef CHIBI_CIRCLE
    if(p!=end || x!=(1u<<23)){failed=true;return nullptr;}
#else
    if(p!=end || x!=(1u<<23))throw std::runtime_error("Invalid page");
#endif
    return p;
}
}
namespace chibi { uint8_t *layerMemory(); }
