#pragma once
#include <cstdint>
namespace chibi::yomi {
struct Reading {
    char phones[200]{};
    char tokens[512]{};
    int64_t us = 0;
};
using ReadAt = bool (*)(int offset, void *dst, int bytes);
#ifdef CHIBI_MAPPED
bool initMapped(const int8_t *data, int bytes);
#else
bool init(ReadAt read);
#endif
int readBatch(const char *const *,int,Reading *);
bool prepare();
bool readEcho(const char *,const char *,Reading &,bool reuseContext=false);
bool read(const char *utf8, Reading &out, bool compactReading = false);
} // namespace chibi::yomi
