// 5dc3b25986622949, CS_TV_Tiled: the water's tiles without local lights.
// Same march and slice writes as the local-light tiles, with no light loop: one group
// per entry of the tile list, read forwards. Keep all 64 lanes at the group meetings
// even if only one 32-lane half has work.
#define TV_TILED
#define TV_NO_LIGHTS
#include "water_transmission.hlsli"
