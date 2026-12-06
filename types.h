/*
    types.h
    
    Shared message format (C++ <-> Python) and constants.
    Included by simulation.cc and bridge.cc. Python reads the constants from
    the compiled module (semcom_bridge.so), so there is a single
    source of truth.
*/
#ifndef TYPES_H
#define TYPES_H

#include <cstdint>

constexpr uint32_t FRAG_BYTES = 1200;   // application payload bytes per UDP packet
constexpr uint32_t MAX_PAYLOAD = 8192;  // max latent bytes per item
constexpr uint32_t OP_ENCODE = 0;
constexpr uint32_t OP_DECODE = 1;

static_assert(MAX_PAYLOAD <= 64 * FRAG_BYTES,
              "rxMask has 64 bits: an item can have at most 64 fragments");

/*
    C++ -> Python request.
*/
struct EnvStruct {
    uint64_t rxMask;
    uint32_t op;
    uint32_t item;
    uint32_t len;
    uint32_t nFrags;
    uint8_t payload[MAX_PAYLOAD];
}; // EnvStruct

/*
    Python -> C++ response.
*/
struct ActStruct {
    uint32_t len;
    uint32_t status;
    float mse;
    float psnr;
    float ssim;
    uint8_t payload[MAX_PAYLOAD];
}; // ActStruct

#endif