#pragma once

#include <lcm/lcm_coretypes.h>

#include <string>

// Double check assumptions about representation of bools on this platform.
static_assert(sizeof(bool) == 1, "bool is not 1 byte???");

/**
 * BOOLEAN
 */
#define __boolean_hash_recursive __int8_t_hash_recursive
#define __boolean_decode_array_cleanup __int8_t_decode_array_cleanup
#define boolean_encoded_size int8_t_encoded_size

static inline __lcm_buffer_size __boolean_encoded_array_size(const bool *p,
                                                             __lcm_buffer_size elements)
{
    (void) p;
    return sizeof(bool) * elements;
}

static inline __lcm_buffer_size __boolean_encode_array(void *_buf, __lcm_buffer_size offset,
                                                       __lcm_buffer_size maxlen, const bool *p,
                                                       __lcm_buffer_size elements)
{
    if (maxlen < elements)
        return -1;

    bool *buf = (bool *) _buf;
    memcpy(&buf[offset], p, elements);

    return elements;
}

static inline __lcm_buffer_size __boolean_decode_array(const void *_buf, __lcm_buffer_size offset,
                                                       __lcm_buffer_size maxlen, bool *p,
                                                       __lcm_buffer_size elements)
{
    if (maxlen < elements)
        return -1;

    const bool *buf = (const bool *) _buf;
    memcpy(p, &buf[offset], elements);

    return elements;
}

static inline __lcm_buffer_size __boolean_clone_array(const bool *p, bool *q,
                                                      __lcm_buffer_size elements)
{
    memcpy(q, p, elements * sizeof(bool));
    return 0;
}

/**
 * STD::STRING
 */

// Encodes each string as an LCM string: an int32 length that counts the terminator, then the bytes
// and the terminator. Unlike the char* overload in lcm_coretypes.h, the length comes from size()
// rather than strlen(), so a string holding a NUL byte encodes to exactly the size
// getEncodedSize() reports and decodes back unchanged.
static inline __lcm_buffer_size __string_encode_array(void *_buf, __lcm_buffer_size offset,
                                                      __lcm_buffer_size maxlen,
                                                      const std::string *p,
                                                      __lcm_buffer_size elements)
{
    __lcm_buffer_size pos = 0;
    for (__lcm_buffer_size element = 0; element < elements; element++) {
        // The length prefix already marks where the string ends, so the terminator is redundant,
        // but it is part of the LCM wire format and must stay. Every LCM decoder (older builds,
        // other languages, lcm-spy) takes length - 1 bytes and would drop the last character of
        // a string sent without it, and recorded logs all carry it, so a decoder that stopped
        // expecting it would return those strings with a trailing NUL that fails equality checks.
        const int32_t length = static_cast<int32_t>(p[element].size() + 1);
        __lcm_buffer_size thislen =
            __int32_t_encode_array(_buf, offset + pos, maxlen - pos, &length, 1);
        if (thislen < 0)
            return thislen;
        pos += thislen;

        thislen = __int8_t_encode_array(_buf, offset + pos, maxlen - pos,
                                        reinterpret_cast<const int8_t *>(p[element].c_str()),
                                        length);
        if (thislen < 0)
            return thislen;
        pos += thislen;
    }
    return pos;
}
