#ifndef TD_CALIBRATION_H
#define TD_CALIBRATION_H
/* Values below are provisional nominal geometry, NOT measured calibration.
   Leave TD_VERIFIED_CALIBRATION=0 until fixture, sign, direction and stops are
   verified face-to-face with 12 V disconnected before enabling bench output. */
#define TD_VERIFIED_CALIBRATION 0
static const float td_scale[4] = {0.066f / 464.64f, 6.283185307f / 8192.f,
                                 6.283185307f / 8192.f, 6.283185307f / 8192.f};
static const int td_encoder_sign[4] = {+1,+1,+1,+1};
#define TD_POSITIVE_PHASE 1
#endif
