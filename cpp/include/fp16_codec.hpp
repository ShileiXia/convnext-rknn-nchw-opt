#ifndef CONVNEXT_FP16_CODEC_HPP
#define CONVNEXT_FP16_CODEC_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace convnext_rknn {

// Zero-dependency IEEE 754 binary16 (FP16) <-> binary32 (FP32) bitwise codec.
// Handles normal numbers, subnormals, signed zeros, +/-Inf, and quiet NaNs.

inline uint16_t float_to_fp16(float value) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    // NaN / Inf
    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        if (mant != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u);  // quiet NaN
        }
        return static_cast<uint16_t>(sign | 0x7C00u);      // +/-Inf
    }

    // Underflow -> subnormal or signed zero
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_mant = mant >> shift;
        // Round-to-nearest-even
        const uint32_t remainder = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (remainder > halfway || (remainder == halfway && (half_mant & 1u) != 0u)) {
            ++half_mant;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }

    // Overflow -> +/-Inf
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    // Normal number with round-to-nearest-even
    uint32_t half_mant = mant >> 13;
    const uint32_t remainder = mant & 0x1FFFu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (half_mant & 1u) != 0u)) {
        ++half_mant;
        if (half_mant == 0x0400u) {
            half_mant = 0u;
            ++exp;
            if (exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_mant);
}

inline float fp16_to_float(uint16_t half) noexcept {
    const uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
    uint32_t exp = (half >> 10) & 0x1Fu;
    uint32_t mant = half & 0x03FFu;
    uint32_t out_bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            out_bits = sign;
        } else {
            // Normalize subnormal FP16 value into FP32 normal range without unsigned underflow.
            int32_t sub_exp = 1;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --sub_exp;
            }
            mant &= 0x03FFu;
            const uint32_t biased_exp = static_cast<uint32_t>(sub_exp + (127 - 15));
            out_bits = sign | (biased_exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        out_bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }

    float result = 0.0f;
    std::memcpy(&result, &out_bits, sizeof(result));
    return result;
}

inline void float_buffer_to_fp16(const float* src, uint16_t* dst, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        dst[i] = float_to_fp16(src[i]);
    }
}

inline void fp16_buffer_to_float(const uint16_t* src, float* dst, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        dst[i] = fp16_to_float(src[i]);
    }
}

}  // namespace convnext_rknn

#endif  // CONVNEXT_FP16_CODEC_HPP
