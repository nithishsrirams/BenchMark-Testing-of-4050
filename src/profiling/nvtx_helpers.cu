#include "profiling/nvtx_helpers.h"

#ifdef USE_NVTX
#include <nvtx3/nvToolsExt.h>

void mxNvtxRangePush(const char* name) {
    ::nvtxRangePushA(name);
}

void mxNvtxRangePop() {
    ::nvtxRangePop();
}
#endif

