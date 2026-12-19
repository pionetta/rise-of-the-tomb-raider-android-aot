// hp-mali: CPU BC1-BC7 decode for GPUs without textureCompressionBC
// (Mali-G720). BC formats are substituted with uncompressed equivalents in
// dxgi_format.cpp; uploads of BC block data are decoded here into the
// substituted format instead of being skipped (which rendered black).
// Written from the Direct3D BC format specification. BC6H/BC7 block
// decoders live in hp_bc67_decode.h.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../util/log/log.h"
#include "../util/util_string.h"
#include "../vulkan/vulkan_loader.h"
#include "hp_bc67_decode.h"

namespace dxvk {
namespace hpbc {

inline bool isBcFormat(VkFormat f) {
  switch (f) {
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK: case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
    case VK_FORMAT_BC2_UNORM_BLOCK: case VK_FORMAT_BC2_SRGB_BLOCK:
    case VK_FORMAT_BC3_UNORM_BLOCK: case VK_FORMAT_BC3_SRGB_BLOCK:
    case VK_FORMAT_BC4_UNORM_BLOCK: case VK_FORMAT_BC4_SNORM_BLOCK:
    case VK_FORMAT_BC5_UNORM_BLOCK: case VK_FORMAT_BC5_SNORM_BLOCK:
    case VK_FORMAT_BC6H_UFLOAT_BLOCK: case VK_FORMAT_BC6H_SFLOAT_BLOCK:
    case VK_FORMAT_BC7_UNORM_BLOCK: case VK_FORMAT_BC7_SRGB_BLOCK:
      return true;
    default:
      return false;
  }
}

inline uint32_t blockBytes(VkFormat f) {
  switch (f) {
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK: case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
    case VK_FORMAT_BC4_UNORM_BLOCK: case VK_FORMAT_BC4_SNORM_BLOCK:
      return 8;
    default:
      return 16;
  }
}

// Bytes per pixel of the substituted uncompressed format.
inline uint32_t outBytesPerPixel(VkFormat f) {
  switch (f) {
    case VK_FORMAT_BC4_UNORM_BLOCK: case VK_FORMAT_BC4_SNORM_BLOCK: return 1;
    case VK_FORMAT_BC5_UNORM_BLOCK: case VK_FORMAT_BC5_SNORM_BLOCK: return 2;
    case VK_FORMAT_BC6H_UFLOAT_BLOCK: case VK_FORMAT_BC6H_SFLOAT_BLOCK: return 8;
    default: return 4;
  }
}

inline uint16_t rd16(const uint8_t* p) {
  return uint16_t(p[0]) | (uint16_t(p[1]) << 8);
}
inline uint32_t rd32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline void expand565(uint16_t c, uint8_t* rgb) {
  uint32_t r = (c >> 11) & 31, g = (c >> 5) & 63, b = c & 31;
  rgb[0] = uint8_t((r << 3) | (r >> 2));
  rgb[1] = uint8_t((g << 2) | (g >> 4));
  rgb[2] = uint8_t((b << 3) | (b >> 2));
}

// BC1 color block; alphaOut filled when fourColor is false and index==3.
inline void decodeColorBlock(const uint8_t* blk, bool forceFourColor, uint8_t* out /*16*4 RGBA*/) {
  uint16_t c0 = rd16(blk), c1 = rd16(blk + 2);
  uint32_t idx = rd32(blk + 4);
  uint8_t col[4][4];
  expand565(c0, col[0]); col[0][3] = 255;
  expand565(c1, col[1]); col[1][3] = 255;
  if (c0 > c1 || forceFourColor) {
    for (int i = 0; i < 3; i++) {
      col[2][i] = uint8_t((2 * col[0][i] + col[1][i] + 1) / 3);
      col[3][i] = uint8_t((col[0][i] + 2 * col[1][i] + 1) / 3);
    }
    col[2][3] = col[3][3] = 255;
  } else {
    for (int i = 0; i < 3; i++)
      col[2][i] = uint8_t((col[0][i] + col[1][i]) / 2);
    col[2][3] = 255;
    col[3][0] = col[3][1] = col[3][2] = col[3][3] = 0;
  }
  for (int i = 0; i < 16; i++) {
    int s = (idx >> (2 * i)) & 3;
    std::memcpy(out + 4 * i, col[s], 4);
  }
}

// One BC4-style channel. For SNORM, endpoints/values are signed and the
// output byte holds the int8 value bit pattern.
inline void decodeChannelBlock(const uint8_t* blk, bool snorm, uint8_t* out /*16*/) {
  int e0 = blk[0], e1 = blk[1];
  if (snorm) { e0 = int8_t(blk[0]); e1 = int8_t(blk[1]); }
  int val[8];
  val[0] = e0; val[1] = e1;
  if (e0 > e1) {
    for (int i = 1; i <= 6; i++)
      val[1 + i] = ((7 - i) * e0 + i * e1) / 7;
  } else {
    for (int i = 1; i <= 4; i++)
      val[1 + i] = ((5 - i) * e0 + i * e1) / 5;
    val[6] = snorm ? -128 : 0;
    val[7] = snorm ? 127 : 255;
  }
  uint64_t idx = 0;
  for (int i = 0; i < 6; i++) idx |= uint64_t(blk[2 + i]) << (8 * i);
  for (int i = 0; i < 16; i++)
    out[i] = uint8_t(val[(idx >> (3 * i)) & 7]);
}

inline void decodeBlock(VkFormat f, const uint8_t* blk, uint8_t* out /*16 * outBpp, tight*/) {
  switch (f) {
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK: case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
      decodeColorBlock(blk, false, out);
      break;
    case VK_FORMAT_BC2_UNORM_BLOCK: case VK_FORMAT_BC2_SRGB_BLOCK: {
      decodeColorBlock(blk + 8, true, out);
      for (int i = 0; i < 16; i++) {
        uint8_t a = (blk[i / 2] >> (4 * (i & 1))) & 15;
        out[4 * i + 3] = uint8_t(a * 17);
      }
      break;
    }
    case VK_FORMAT_BC3_UNORM_BLOCK: case VK_FORMAT_BC3_SRGB_BLOCK: {
      decodeColorBlock(blk + 8, true, out);
      uint8_t alpha[16];
      decodeChannelBlock(blk, false, alpha);
      for (int i = 0; i < 16; i++) out[4 * i + 3] = alpha[i];
      break;
    }
    case VK_FORMAT_BC4_UNORM_BLOCK: case VK_FORMAT_BC4_SNORM_BLOCK:
      decodeChannelBlock(blk, f == VK_FORMAT_BC4_SNORM_BLOCK, out);
      break;
    case VK_FORMAT_BC5_UNORM_BLOCK: case VK_FORMAT_BC5_SNORM_BLOCK: {
      bool snorm = f == VK_FORMAT_BC5_SNORM_BLOCK;
      uint8_t r[16], g[16];
      decodeChannelBlock(blk, snorm, r);
      decodeChannelBlock(blk + 8, snorm, g);
      for (int i = 0; i < 16; i++) { out[2 * i] = r[i]; out[2 * i + 1] = g[i]; }
      break;
    }
    case VK_FORMAT_BC6H_UFLOAT_BLOCK: case VK_FORMAT_BC6H_SFLOAT_BLOCK:
      hp_decode_bc6h_block(blk, reinterpret_cast<uint16_t*>(out), 4 * 8,
                           f == VK_FORMAT_BC6H_SFLOAT_BLOCK);
      break;
    case VK_FORMAT_BC7_UNORM_BLOCK: case VK_FORMAT_BC7_SRGB_BLOCK:
      hp_decode_bc7_block(blk, out, 4 * 4);
      break;
    default:
      std::memset(out, 0, 16 * outBytesPerPixel(f));
      break;
  }
}

// Decode a whole subresource. Source pitches are in bytes; a zero slice
// pitch means tightly packed slices. Output is tightly packed:
// rowPitch = extent.width * outBpp, slicePitch = rowPitch * extent.height.
inline std::vector<uint8_t> decode(VkFormat f, const void* src,
                                   uint32_t srcRowPitch, uint32_t srcSlicePitch,
                                   VkExtent3D extent) {
  uint32_t bpp = outBytesPerPixel(f);
  uint32_t bb = blockBytes(f);
  uint32_t blocksX = (extent.width + 3) / 4;
  uint32_t blocksY = (extent.height + 3) / 4;
  if (!srcRowPitch) srcRowPitch = blocksX * bb;
  if (!srcSlicePitch) srcSlicePitch = srcRowPitch * blocksY;
  uint32_t rowPitch = extent.width * bpp;
  std::vector<uint8_t> out(size_t(rowPitch) * extent.height * extent.depth);
  // hp-diag: prove decode actually runs and produces non-black data
  // (Mali black screen persisted after the decoder landed, 19 Dec 2026).
  static std::atomic<uint64_t> hpCalls[8] = {};
  static std::atomic<uint64_t> hpNonzero[8] = {};
  int hpIdx = f == VK_FORMAT_BC6H_UFLOAT_BLOCK || f == VK_FORMAT_BC6H_SFLOAT_BLOCK ? 6
    : f == VK_FORMAT_BC7_UNORM_BLOCK || f == VK_FORMAT_BC7_SRGB_BLOCK ? 7
    : f == VK_FORMAT_BC4_UNORM_BLOCK || f == VK_FORMAT_BC4_SNORM_BLOCK ? 4
    : f == VK_FORMAT_BC5_UNORM_BLOCK || f == VK_FORMAT_BC5_SNORM_BLOCK ? 5
    : f == VK_FORMAT_BC2_UNORM_BLOCK || f == VK_FORMAT_BC2_SRGB_BLOCK ? 2
    : f == VK_FORMAT_BC3_UNORM_BLOCK || f == VK_FORMAT_BC3_SRGB_BLOCK ? 3 : 1;
  uint64_t hpN = ++hpCalls[hpIdx];
  const uint8_t* s = reinterpret_cast<const uint8_t*>(src);
  uint8_t tmp[16 * 8];
  for (uint32_t z = 0; z < extent.depth; z++) {
    for (uint32_t by = 0; by < blocksY; by++) {
      for (uint32_t bx = 0; bx < blocksX; bx++) {
        const uint8_t* blk = s + size_t(z) * srcSlicePitch + size_t(by) * srcRowPitch + size_t(bx) * bb;
        decodeBlock(f, blk, tmp);
        for (uint32_t y = 0; y < 4; y++) {
          uint32_t py = by * 4 + y;
          if (py >= extent.height) break;
          uint32_t px = bx * 4;
          uint32_t w = extent.width - px < 4 ? extent.width - px : 4;
          uint8_t* dst = out.data() + (size_t(z) * extent.height + py) * rowPitch + size_t(px) * bpp;
          std::memcpy(dst, tmp + size_t(y) * 4 * bpp, size_t(w) * bpp);
        }
      }
    }
  }
  uint64_t hpNz = 0;
  for (size_t i = 0; i < out.size(); i += 64)
    if (out[i]) hpNz++;
  hpNonzero[hpIdx] += hpNz;
  if (hpN <= 3 || hpN % 500 == 0)
    Logger::warn(str::format("hp-diag bc-decode fmt=", int(f), " bc", hpIdx,
      " call=", hpN, " extent=", extent.width, "x", extent.height, "x", extent.depth,
      " srcPitch=", srcRowPitch, "/", srcSlicePitch,
      " nonzeroSamples=", hpNz, "/", (out.size() + 63) / 64,
      " totals bc1=", hpCalls[1].load(), " bc2=", hpCalls[2].load(),
      " bc3=", hpCalls[3].load(), " bc4=", hpCalls[4].load(),
      " bc5=", hpCalls[5].load(), " bc6=", hpCalls[6].load(),
      " bc7=", hpCalls[7].load()));
  return out;
}

} // namespace hpbc
} // namespace dxvk
