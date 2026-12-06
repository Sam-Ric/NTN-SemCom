/*
    types.h
    
    Definition of the data structures.
*/
#ifndef TYPES_H
#define TYPES_H

#include <cstdint>

constexpr uint32_t LATENT_DIM = 32;

/*
    Data about the data channel at a determined simulation's step.
*/
struct EnvStruct {
    uint32_t step;              // simulation discrete step
    int32_t sat_index;         // index of the serving LEO satellite (-1 = outage | 0+ = active index)
    double delay_ms;            // current channel delay
    double snr_db;              // current channel SNR in dB
    float latent[LATENT_DIM];   // latent data
};

/*
    Data forwarded into the scenario.
*/
struct ActStruct {
    float latent[LATENT_DIM];   // latent data
    float recon_loss;           // reconstruction error
    uint8_t valid;              // 1 = valid latent | 0 = skipped/outage
};

#endif