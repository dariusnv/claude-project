// ffd9788ba9fec033, compute: RTShadowTrace32TemporalHQ_OneOver2RPP_Tiled.
//
// Runs RTShadowTrace32TemporalHQ_Tiled (1250dc0656b3c091), which traces every pixel of a tile each
// frame. The console's own code traces one in two and gives the others their history, which
// Ray Reconstruction cannot take raw: what moves would keep a stale shadow in half its pixels.
// Both programs take the same bindings, user data, tile list and outputs, and a tile goes from
// one rate to the other between the console's own frames.

#define LARP_SUN_TWO_GROUPS
#include "1250dc0656b3c091.compute.hlsl"
