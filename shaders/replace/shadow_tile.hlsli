// Reductions over one 8 x 8 tile of TraceShadowRays_Fullres (4e816e1ef600ddcf), whose group is the tile and the
// console's wave of 64 lanes: on the host it is two waves of 32 ([WaveSize(32)] [numthreads(64, 1, 1)]), so a
// wave reduction alone is half a tile's. Each host wave stores its own result in the slot of its half (`lane` is
// the console lane, 0 to 63), the waves meet, and every lane combines the two. Each reduction has its own slots,
// so a wave that is ahead cannot write a slot the other still reads. A call must be reached by both waves or by
// neither (a group barrier is inside it).
// From fablinoo/kelvaroq 0.3.1-test.46, engine/shaders/replace/shadow_tile.hlsli (its form for any lane count,
// fixed here at the two waves the including file states).
struct TileMoments
{
    uint lo;       // the least and the greatest code of the tile: equal where every lane has the same
    uint hi;
    float sum;     // of the visibilities
    float squares; // of their squares
};

groupshared TileMoments tile_parts[2];
groupshared uint tile_votes[2];
groupshared float tile_depths[2];
groupshared uint tile_first_word;

// Console lane 0's `word`, in every lane.
uint tile_first(uint lane, uint word)
{
    if (lane == 0u)
        tile_first_word = word;
    GroupMemoryBarrierWithGroupSync();
    return tile_first_word;
}

// Whether `predicate` holds in any lane of the tile.
bool tile_any(uint lane, bool predicate)
{
    bool voted = WaveActiveAnyTrue(predicate);
    if (WaveIsFirstLane())
        tile_votes[lane >> 5u] = uint(voted);
    GroupMemoryBarrierWithGroupSync();
    return (tile_votes[0] | tile_votes[1]) != 0u;
}

float tile_min(uint lane, float depth)
{
    float nearest = WaveActiveMin(depth);
    if (WaveIsFirstLane())
        tile_depths[lane >> 5u] = nearest;
    GroupMemoryBarrierWithGroupSync();
    return min(tile_depths[0], tile_depths[1]);
}

// Comparing the extremes also finds two halves that are each constant with different codes.
TileMoments tile_moments(uint lane, uint code, float visibility, float square)
{
    TileMoments part;
    part.lo = WaveActiveMin(code);
    part.hi = WaveActiveMax(code);
    part.sum = WaveActiveSum(visibility);
    part.squares = WaveActiveSum(square);
    if (WaveIsFirstLane())
        tile_parts[lane >> 5u] = part;
    GroupMemoryBarrierWithGroupSync();
    TileMoments tile = tile_parts[0];
    tile.lo = min(tile.lo, tile_parts[1].lo);
    tile.hi = max(tile.hi, tile_parts[1].hi);
    tile.sum += tile_parts[1].sum;
    tile.squares += tile_parts[1].squares;
    return tile;
}
