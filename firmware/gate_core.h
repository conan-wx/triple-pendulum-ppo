#ifndef TD_GATE_CORE_H
#define TD_GATE_CORE_H
#include <stdbool.h>
#include <stdint.h>

enum { TD_DISARMED, TD_ARMED, TD_FAULTED };
enum {
    TD_OK, TD_DISABLED, TD_INTERLOCK, TD_ENCODER,
    TD_ENVELOPE, TD_TIMING, TD_COMMAND, TD_DRIVER
};
typedef struct {
    int mode, reason;
    float action;
    uint32_t used_sequence;
    bool had_command;
} td_gate_t;

typedef struct {
    float obs[8];
    uint32_t dt_us, command_age_us, command_sequence;
    int request_permille;
    bool bench_commissioned, key_on, feedback_ok, calibrated, encoder_ok, driver_ok;
} td_input_t;

typedef struct { bool wake; float command; } td_output_t;
void td_init(td_gate_t *gate);
void td_raise(td_gate_t *gate, int reason);
void td_stop(td_gate_t *gate);
bool td_reset(td_gate_t *gate, bool key_off, bool power_feedback_off);
bool td_arm(td_gate_t *gate, const td_input_t *in);
td_output_t td_step(td_gate_t *gate, const td_input_t *in);
bool td_quad(int32_t *count, uint8_t *prior, uint8_t current);
#endif
