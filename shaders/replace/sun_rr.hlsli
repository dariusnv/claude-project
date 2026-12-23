// For the RTShadowTrace32 programs that trace every pixel each frame. Their b0 row zero is
// unused: the host writes the Ray Reconstruction flag and the frame number there. A one-frame
// mean and zero blur width leave each fresh sample for Ray Reconstruction to denoise. The
// block's classification (width.y) stays as it is.
bool sun_rr(uint word)
{
    return word == 0x52523173u;
}

uint sun_rr_frames(uint word, uint cap)
{
    return sun_rr(word) ? asuint(1.0f) : cap;
}

float4 sun_rr_width(uint word, float4 width)
{
    return sun_rr(word) ? float4(0.0f, width.y, 0.0f, 0.0f) : width;
}

// One 4-byte word of an input to xxHash32 (Collet's): the accumulator, the word added and mixed in.
uint sun_rr_xxhash32_word(uint h, uint word)
{
    h = h + word * 3266489917u;
    return ((h << 17u) | (h >> 15u)) * 668265263u;
}

// xxHash32 of the 12 bytes of x, y and z (each little-endian, in that order), with a seed of 0: the
// accumulator starts at PRIME32_5 + the input's length, takes the three words, and is mixed at the end.
uint sun_rr_xxhash32(uint x, uint y, uint z)
{
    uint h = 374761393u + 12u;
    h = sun_rr_xxhash32_word(h, x);
    h = sun_rr_xxhash32_word(h, y);
    h = sun_rr_xxhash32_word(h, z);
    h = (h ^ (h >> 15u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    return h ^ (h >> 16u);
}

// Draw from all 128 x 128 x 8 texels. Hash the whole source pixel, including
// where a lane borrows its neighbour's sample, so the pattern does not repeat.
uint sun_rr_noise(uint word, uint seed, uint index, uint x, uint y)
{
    return sun_rr(word) ? ((index & ~0x1ffffu) | (sun_rr_xxhash32(x, y, seed) & 0x1ffffu)) : index;
}
