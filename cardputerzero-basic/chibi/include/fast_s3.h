#pragma once
#include <stdint.h>
// CPZ BASIC port (CardputerZero / Circle AArch64): esp_timer is
// replaced by chibi_time_us() provided by bridge.cpp (Circle CTimer).
extern "C" uint32_t chibi_time_us(void);
namespace chibi {int8_t *borrowTile(int i);}
namespace timing {
inline uint32_t unpack,ff,attention,conv,yomi,tts;
struct Scope {
    uint32_t &total;
    uint32_t start=chibi_time_us();
    explicit Scope(uint32_t &v):total(v){}
    ~Scope(){total+=chibi_time_us()-start;}
};
}
