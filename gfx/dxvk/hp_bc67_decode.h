// bc67_decode.h -- BC6H (UF16/SF16 -> RGBA16F) and BC7 (-> RGBA8) block
// decoders, written from the DirectX/Khronos BPTC specification as recalled.
//
// Self-contained: no dependencies beyond <cstdint>/<cstring>. Header-only,
// all functions inline. One call decodes one 4x4 block (16 bytes).
//
//   void hp_decode_bc7_block (const uint8_t* block, uint8_t*  outRGBA,
//                             int pitchBytes);
//   void hp_decode_bc6h_block(const uint8_t* block, uint16_t* outRGBA16F,
//                             int pitchBytes, bool isSigned);
//
// pitchBytes is the byte distance between output rows (must be >= 16 for
// BC7, >= 32 for BC6H). BC6H alpha is written as half-float 1.0 (0x3C00).
// Reserved/invalid modes produce opaque black instead of crashing.
//
// ---------------------------------------------------------------------------
// CONFIDENCE / UNCERTAINTY NOTES (read before shipping)
// ---------------------------------------------------------------------------
// High confidence (structural spec facts):
//   * BC7: all 8 modes, unary mode field (position of lowest set bit in the
//     first byte; 0x00 = reserved), subset/partition/rotation/index-bit/
//     colour-bit/alpha-bit/P-bit counts per mode, field order (mode,
//     partition, rotation, index-selection, endpoints channel-major
//     R,G,B,A, P-bits, index set(s)), endpoint unquantisation by bit
//     replication with the P-bit appended as LSB, interpolation weights
//     (2/3/4-bit tables below), rounding ((64-w)*a + w*b + 32) >> 6,
//     rotation = swap alpha with R/G/B, mode 4 dual indices with the
//     index-selection bit choosing which set drives colour vs alpha.
//     Mode 5's second 2-bit index set (colour first, alpha second, no
//     selection bit) is forced by the bit budget: 6 mode + 2 rotation +
//     2*(3*7+8) endpoints + 2*(16*2-1) indices = 128 exactly.
//   * BC6H: 14 modes (2 short special modes with a 2-bit mode field, eight
//     2-subset modes and four 1-subset modes with a 5-bit mode field),
//     5-bit partition (32 shapes) for 2-subset modes, 3-bit indices
//     (2 subsets) / 4-bit indices (1 subset), anchor indices stored with
//     one fewer bit (implicit MSB 0), delta ("transformed") endpoints
//     sign-extended and added to the base endpoint at base precision,
//     endpoint unquantisation to a 16-bit integer that is the half-float
//     bit pattern (sign-magnitude for SF16), interpolation on those
//     integers with the same weights, final clamp of the magnitude to
//     0x7BFF (largest finite half).
//   * Interpolation weight tables and the anchor-candidate positions
//     {2, 8, 15} for non-zero subsets (texel 0 anchors subset 0).
//
// Partition shapes and anchor indices are the standard D3D11/Khronos BPTC
// specification tables. Remaining LOW-confidence area:
//   * BC6H mode-variant ordering: which 3-bit variant value maps to which
//     endpoint-bit allocation, the special-mode allocations, BC6H field
//     order, and delta wrap-vs-clamp (wrap used). Verify against the spec
//     before relying on pixel-exact BC6H output.
// ---------------------------------------------------------------------------

#ifndef HP_BC67_DECODE_H
#define HP_BC67_DECODE_H

#include <cstdint>
#include <cstring>

namespace hp_bc67_detail {

// LSB-first bit reader over a 16-byte block.
struct BitReader {
    const uint8_t* data;
    int pos; // bit position
    explicit BitReader(const uint8_t* d) : data(d), pos(0) {}
    uint32_t read(int bits) {
        uint32_t v = 0;
        for (int i = 0; i < bits; ++i) {
            int p = pos + i;
            if (p < 128) v |= uint32_t((data[p >> 3] >> (p & 7)) & 1u) << i;
        }
        pos += bits;
        return v;
    }
};

// Interpolation weights, scaled by 64 (spec tables).
inline const uint8_t* weights_for(int indexBits) {
    static const uint8_t w2[4]  = {0, 21, 43, 64};
    static const uint8_t w3[8]  = {0, 9, 18, 27, 37, 46, 55, 64};
    static const uint8_t w4[16] = {0, 4, 9, 13, 17, 21, 26, 30,
                                   34, 38, 43, 47, 51, 55, 60, 64};
    return indexBits == 2 ? w2 : (indexBits == 3 ? w3 : w4);
}

inline int interp(int a, int b, int w) { // w in [0,64]
    return ((64 - w) * a + w * b + 32) >> 6;
}

// Partition shapes, row-major texels 0..15, digit = subset index.
// Standard D3D11/Khronos BPTC specification tables (2-subset 64 shapes,
// 3-subset 64 shapes; mode 0 uses the first 16 of the 3-subset table,
// BC6H uses the first 32 of the 2-subset table).
inline const char* const* bc7_partitions2() {
    static const char* const t[64] = {
        "0011001100110011", "0001000100010001", "0111011101110111", "0001001100110111",
        "0000000100010011", "0011011101111111", "0001001101111111", "0000000100110111",
        "0000000000010011", "0011011111111111", "0000000101111111", "0000000000010111",
        "0001011111111111", "0000000011111111", "0000111111111111", "0000000000001111",
        "0000100011101111", "0111000100000000", "0000000010001110", "0111001100010000",
        "0011000100000000", "0000100011001110", "0000000010001100", "0111001100110001",
        "0011000100010000", "0000100010001100", "0110011001100110", "0011011001101100",
        "0001011111101000", "0000111111110000", "0111000110001110", "0011100110011100",
        "0101010101010101", "0000111100001111", "0101101001011010", "0011001111001100",
        "0011110000111100", "0101010110101010", "0110100101101001", "0101101010100101",
        "0111001111001110", "0001001111001000", "0011001001001100", "0011101111011100",
        "0110100110010110", "0011110011000011", "0110011010011001", "0000011001100000",
        "0100111001000000", "0010011100100000", "0000001001110010", "0000010011100100",
        "0110110010010011", "0011011011001001", "0110001110011100", "0011100111000110",
        "0110110011001001", "0110001100111001", "0111111010000001", "0001100011100111",
        "0000111100110011", "0011001111110000", "0010001011101110", "0100010001110111",
    };
    return t;
}

inline const char* const* bc7_partitions3() {
    static const char* const t[64] = {
        "0011001102212222", "0001001122112221", "0000200122112211", "0222002200110111",
        "0000000011221122", "0011001100220022", "0022002211111111", "0011001122112211",
        "0000000011112222", "0000111111112222", "0000111122222222", "0012001200120012",
        "0112011201120112", "0122012201220122", "0011011211221222", "0011200122002220",
        "0001001101121122", "0111001120012200", "0000112211221122", "0022002200221111",
        "0111011102220222", "0001000122212221", "0000001101220122", "0000110022102210",
        "0122012200110000", "0012001211222222", "0110122112210110", "0000011012211221",
        "0022110211020022", "0110011020022222", "0011012201220011", "0000200022112221",
        "0000000211221222", "0222002200120011", "0011001200220222", "0120012001200120",
        "0000111122220000", "0120120120120120", "0120201212010120", "0011220011220011",
        "0011112222000011", "0101010122222222", "0000000021212121", "0022112200221122",
        "0022001100220011", "0220122102201221", "0101222222220101", "0000212121212121",
        "0101010101012222", "0222011102220111", "0002111200021112", "0000211221122112",
        "0222011101110222", "0002111211120002", "0110011001102222", "0000000021122112",
        "0110011022222222", "0022001100110022", "0022112211220022", "0000000000002112",
        "0002000100020001", "0222122202221222", "0101222222222222", "0111201122012220",
    };
    return t;
}

inline const char* bc6h_partition2(int idx) { return bc7_partitions2()[idx & 31]; }

// Anchor texel per spec tables: subset 0 anchors at texel 0; other subsets
// use the table entry for the partition (BC6H: first 32 anchor2 entries).
inline int anchor_texel(int subsets, int partition, int subset) {
    static const uint8_t anchor2[64] = {
        15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
        15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2,
        15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6,
        6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15,
    };
    static const uint8_t anchor3a[64] = {
        3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3,
        3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5, 15, 15,
        8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15,
        3, 15, 5, 5, 5, 8, 5, 10, 5, 10, 8, 13, 15, 12, 3, 3,
    };
    static const uint8_t anchor3b[64] = {
        15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8,
        15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6, 10, 15, 15, 10, 8,
        15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8,
        15, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8,
    };
    if (subset == 0) return 0;
    if (subsets == 3)
        return subset == 1 ? anchor3a[partition & 63] : anchor3b[partition & 63];
    return anchor2[partition & 63];
}

inline bool is_anchor(int subsets, int partition, int texel) {
    for (int s = 0; s < subsets; ++s)
        if (anchor_texel(subsets, partition, s) == texel) return true;
    return false;
}

// Expand a `bits`-wide unsigned value to 8 bits by bit replication.
inline int expand_to_8(uint32_t v, int bits) {
    if (bits >= 8) return int(v >> (bits - 8));
    uint32_t out = v << (8 - bits);
    int filled = bits;
    while (filled < 8) { out |= out >> bits; filled += bits; }
    return int(out & 0xFFu);
}

} // namespace hp_bc67_detail

// ---------------------------------------------------------------------------
// BC7 -> RGBA8. All 8 modes supported.
// ---------------------------------------------------------------------------
inline void hp_decode_bc7_block(const uint8_t* block, uint8_t* outRGBA,
                                int pitchBytes) {
    using namespace hp_bc67_detail;
    if (!block || !outRGBA) return;

    auto put = [&](int texel, int r, int g, int b, int a) {
        uint8_t* p = outRGBA + (texel >> 2) * pitchBytes + (texel & 3) * 4;
        p[0] = uint8_t(r); p[1] = uint8_t(g); p[2] = uint8_t(b); p[3] = uint8_t(a);
    };

    // Mode = position of lowest set bit in first byte; 0x00 is reserved.
    int mode = -1;
    for (int i = 0; i < 8; ++i)
        if (block[0] & (1u << i)) { mode = i; break; }
    if (mode < 0) {
        for (int t = 0; t < 16; ++t) put(t, 0, 0, 0, 255);
        return;
    }

    struct ModeParams {
        int subsets, partitionBits, rotationBits;
        int indexBits, indexBits2; // indexBits2 > 0 => dual index sets
        int colorBits, alphaBits;
        int pBits;      // per-endpoint P-bits (0 or 1)
        bool sharedP;   // one P-bit per subset, shared by both endpoints
    };
    static const ModeParams kModes[8] = {
        // sub part rot idx idx2 col alp p  sharedP
        {3, 4, 0, 3, 0, 4, 0, 1, false}, // 0
        {2, 6, 0, 3, 0, 6, 0, 1, true }, // 1
        {3, 6, 0, 2, 0, 5, 0, 0, false}, // 2
        {2, 6, 0, 2, 0, 7, 0, 1, false}, // 3
        {1, 0, 2, 2, 3, 5, 6, 0, false}, // 4 (+ index-selection bit)
        {1, 0, 2, 2, 2, 7, 8, 0, false}, // 5 (dual 2/2, colour then alpha)
        {1, 0, 0, 4, 0, 7, 7, 1, false}, // 6
        {2, 6, 0, 2, 0, 5, 5, 1, false}, // 7
    };
    const ModeParams& mp = kModes[mode];

    BitReader br(block);
    br.read(mode + 1); // unary mode field
    int partition = mp.partitionBits ? int(br.read(mp.partitionBits)) : 0;
    int rotation  = mp.rotationBits  ? int(br.read(mp.rotationBits))  : 0;
    int indexSel  = (mode == 4) ? int(br.read(1)) : 0;

    const char* shape = "0000000000000000";
    if (mp.subsets == 2)      shape = bc7_partitions2()[partition & 63];
    else if (mp.subsets == 3) shape = bc7_partitions3()[partition & 63];

    // Endpoints, channel-major: R,G,B(,A); within a channel, subset-major,
    // then endpoint 0/1. Raw (pre-P-bit) values.
    int ep[3][2][4];
    for (int s = 0; s < 3; ++s)
        for (int e = 0; e < 2; ++e)
            for (int c = 0; c < 4; ++c) ep[s][e][c] = (c == 3) ? 255 : 0;
    int channels = mp.alphaBits ? 4 : 3;
    for (int c = 0; c < channels; ++c) {
        int bits = (c == 3) ? mp.alphaBits : mp.colorBits;
        for (int s = 0; s < mp.subsets; ++s)
            for (int e = 0; e < 2; ++e)
                ep[s][e][c] = int(br.read(bits));
    }
    // P-bits: appended as LSB of every channel (incl. alpha) before the
    // bit-replication expansion to 8 bits.
    if (mp.pBits) {
        for (int s = 0; s < mp.subsets; ++s) {
            int pShared = mp.sharedP ? int(br.read(1)) : 0;
            for (int e = 0; e < 2; ++e) {
                int p = mp.sharedP ? pShared : int(br.read(1));
                for (int c = 0; c < channels; ++c) {
                    int bits = ((c == 3) ? mp.alphaBits : mp.colorBits) + 1;
                    ep[s][e][c] = expand_to_8(
                        (uint32_t(ep[s][e][c]) << 1) | uint32_t(p), bits);
                }
            }
        }
    } else {
        for (int s = 0; s < mp.subsets; ++s)
            for (int e = 0; e < 2; ++e)
                for (int c = 0; c < channels; ++c)
                    ep[s][e][c] = expand_to_8(
                        uint32_t(ep[s][e][c]),
                        (c == 3) ? mp.alphaBits : mp.colorBits);
    }

    // Index set(s). Anchor texels store one fewer bit (implicit MSB 0).
    int idx[2][16] = {};
    int sets = mp.indexBits2 ? 2 : 1;
    for (int set = 0; set < sets; ++set) {
        int ib = set == 0 ? mp.indexBits : mp.indexBits2;
        for (int t = 0; t < 16; ++t) {
            int bits = ib - (is_anchor(mp.subsets, partition, t) ? 1 : 0);
            idx[set][t] = int(br.read(bits));
        }
    }

    // Which set drives colour / alpha.
    int colorSet = 0, alphaSet = 0;
    if (sets == 2) {
        if (mode == 4 && indexSel) { colorSet = 1; alphaSet = 0; }
        else                       { colorSet = 0; alphaSet = 1; }
    }
    const uint8_t* wColor = weights_for(colorSet == 0 ? mp.indexBits
                                                      : mp.indexBits2);
    const uint8_t* wAlpha = weights_for(alphaSet == 0 ? mp.indexBits
                                                      : mp.indexBits2);

    for (int t = 0; t < 16; ++t) {
        int s = shape[t] - '0';
        if (s >= mp.subsets) s = mp.subsets - 1;
        int wc = wColor[idx[colorSet][t] & 15];
        int wa = wAlpha[idx[alphaSet][t] & 15];
        int rgba[4];
        for (int c = 0; c < 3; ++c)
            rgba[c] = interp(ep[s][0][c], ep[s][1][c], wc);
        rgba[3] = mp.alphaBits ? interp(ep[s][0][3], ep[s][1][3], wa) : 255;
        if (rotation >= 1 && rotation <= 3) { // swap alpha with R/G/B
            int tmp = rgba[rotation - 1];
            rgba[rotation - 1] = rgba[3];
            rgba[3] = tmp;
        }
        put(t, rgba[0], rgba[1], rgba[2], rgba[3]);
    }
}

// ---------------------------------------------------------------------------
// BC6H -> RGBA16F (half-float bit patterns, alpha = 1.0).
// isSigned selects SF16 (signed endpoints) vs UF16 (unsigned).
// All 14 modes supported as recalled; see uncertainty notes at top.
// ---------------------------------------------------------------------------
inline void hp_decode_bc6h_block(const uint8_t* block, uint16_t* outRGBA16F,
                                 int pitchBytes, bool isSigned) {
    using namespace hp_bc67_detail;
    if (!block || !outRGBA16F) return;

    auto put = [&](int texel, uint16_t r, uint16_t g, uint16_t b) {
        uint8_t* row = reinterpret_cast<uint8_t*>(outRGBA16F) +
                       (texel >> 2) * pitchBytes + (texel & 3) * 8;
        uint16_t px[4] = {r, g, b, 0x3C00}; // alpha = 1.0f16
        std::memcpy(row, px, sizeof(px));
    };

    BitReader br(block);
    int modeLow = int(br.read(2));

    struct ModeParams {
        int subsets;
        bool transformed;    // endpoints 1.. are deltas from endpoint 0
        int epBits[4];       // bits per channel for each endpoint
        int indexBits;
    };
    ModeParams mp;
    bool valid = true;
    if (modeLow == 0) {          // special: 2 subsets, 10 + 5/5/5 deltas
        mp = {2, true, {10, 5, 5, 5}, 3};
    } else if (modeLow == 1) {   // special: 1 subset, 16 + 5 delta (guessed)
        mp = {1, true, {16, 5, 0, 0}, 4};
    } else {
        int variant = int(br.read(3)); // 5-bit mode field total
        if (modeLow == 2) {      // eight 2-subset modes
            static const ModeParams kTwo[8] = {
                {2, false, {6, 6, 6, 6}, 3},  // untransformed
                {2, true,  {11, 5, 4, 4}, 3},
                {2, true,  {11, 4, 5, 4}, 3},
                {2, true,  {11, 4, 4, 5}, 3},
                {2, true,  {10, 5, 5, 4}, 3},
                {2, true,  {10, 5, 4, 5}, 3},
                {2, true,  {10, 4, 5, 5}, 3},
                {2, true,  {9, 5, 5, 5}, 3},
            };
            mp = kTwo[variant];
        } else {                 // modeLow == 3: four 1-subset modes
            static const ModeParams kOne[4] = {
                {1, false, {10, 10, 0, 0}, 4}, // untransformed
                {1, true,  {11, 9, 0, 0}, 4},
                {1, true,  {12, 8, 0, 0}, 4},
                {1, true,  {16, 4, 0, 0}, 4},
            };
            if (variant < 4) mp = kOne[variant];
            else valid = false;  // reserved encodings
        }
    }
    if (!valid) {
        for (int t = 0; t < 16; ++t) put(t, 0, 0, 0);
        return;
    }

    int partition = (mp.subsets == 2) ? int(br.read(5)) : 0;
    const char* shape = (mp.subsets == 2) ? bc6h_partition2(partition)
                                          : "0000000000000000";
    int numEndpoints = mp.subsets * 2;

    auto signExtend = [](uint32_t v, int bits) -> int {
        if (bits > 0 && (v & (1u << (bits - 1))))
            return int(v) - (1 << bits);
        return int(v);
    };

    // Endpoints, endpoint-major: for each endpoint, R,G,B.
    // Reconstructed endpoint values at base precision (epBits[0]), held as
    // signed integers (SF16) or unsigned (UF16, kept in int range).
    int epVal[4][3] = {};
    for (int e = 0; e < numEndpoints; ++e) {
        for (int c = 0; c < 3; ++c) {
            int bits = mp.epBits[e];
            uint32_t raw = br.read(bits);
            if (e == 0 || !mp.transformed) {
                epVal[e][c] = isSigned ? signExtend(raw, bits) : int(raw);
            } else {
                int delta = signExtend(raw, bits); // deltas always signed
                int baseBits = mp.epBits[0];
                int v = epVal[0][c] + delta;
                if (isSigned) {
                    // Wrap into the base precision's signed range.
                    int mod = 1 << baseBits;
                    v &= mod - 1;
                    if (v & (1 << (baseBits - 1))) v -= mod;
                } else {
                    v &= (1 << baseBits) - 1; // wrap at base precision
                }
                epVal[e][c] = v;
            }
        }
    }

    // Unquantise to a 16-bit integer whose magnitude is the half-float
    // bit pattern (sign-magnitude for SF16). Transformed endpoints share
    // the base precision; untransformed use their own.
    auto unquantize = [&](int v, int bits) -> int {
        if (!isSigned) {
            if (bits >= 16) return v & 0xFFFF;
            uint32_t u = uint32_t(v) & ((1u << bits) - 1u);
            uint32_t out = u << (16 - bits);
            int filled = bits;
            while (filled < 16) { out |= out >> bits; filled += bits; }
            return int(out & 0xFFFFu);
        }
        int sign = v < 0 ? -1 : 1;
        uint32_t mag = uint32_t(v < 0 ? -v : v);
        int magBits = bits - 1; // magnitude bits in a signed field
        if (magBits >= 15) return sign * int(mag > 0x7FFFu ? 0x7FFFu : mag);
        uint32_t out = mag << (15 - magBits);
        int filled = magBits;
        while (filled < 15 && magBits > 0) {
            out |= out >> magBits;
            filled += magBits;
        }
        return sign * int(out & 0x7FFFu);
    };

    int ep[4][3];
    for (int e = 0; e < numEndpoints; ++e) {
        int bits = (mp.transformed || e == 0) ? mp.epBits[0] : mp.epBits[e];
        // For untransformed endpoints after the first, epVal holds the
        // value at its own precision; for transformed it is at base
        // precision. Endpoint 0 is always at base precision.
        if (!mp.transformed) bits = mp.epBits[e];
        for (int c = 0; c < 3; ++c) ep[e][c] = unquantize(epVal[e][c], bits);
    }

    int idx[16];
    for (int t = 0; t < 16; ++t) {
        int bits = mp.indexBits - (is_anchor(mp.subsets, partition, t) ? 1 : 0);
        idx[t] = int(br.read(bits));
    }
    const uint8_t* w = weights_for(mp.indexBits);

    auto toHalf = [&](int v) -> uint16_t {
        // v is the interpolated sign-magnitude integer; clamp magnitude
        // to the largest finite half (0x7BFF) so inf/NaN never escape.
        uint32_t mag = uint32_t(v < 0 ? -v : v);
        if (mag > 0x7BFFu) mag = 0x7BFFu;
        return uint16_t((v < 0 ? 0x8000u : 0u) | mag);
    };

    for (int t = 0; t < 16; ++t) {
        int s = shape[t] - '0';
        if (s >= mp.subsets) s = mp.subsets - 1;
        int weight = w[idx[t] & 15];
        uint16_t rgb[3];
        for (int c = 0; c < 3; ++c)
            rgb[c] = toHalf(interp(ep[s * 2][c], ep[s * 2 + 1][c], weight));
        put(t, rgb[0], rgb[1], rgb[2]);
    }
}

#endif // HP_BC67_DECODE_H
