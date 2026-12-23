#pragma once
constexpr unsigned asrSize=12937152,asrCRC=0x27e4194a;
constexpr unsigned asrPages[]={ 52912,596096,1140592,1686352,2232160,2777440,3322640,3867152,4410448,4956512,5502112,6048528,6596000,6895616 };
constexpr unsigned yomiMeta=7467840,yomiPages[]={ 8166064,8180912,8394512,8820592,9246368,9672272,10098224,10524112,10950240,11376064,11801872,12369424 };
// CPZ BASIC port: the trio.bin model is loaded from the SD card
// into a single contiguous RAM block; no flash-mmap layout.
