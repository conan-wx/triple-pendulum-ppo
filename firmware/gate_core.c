#include "gate_core.h"
#include <limits.h>
#include <math.h>

void td_init(td_gate_t *g) { *g = (td_gate_t){.reason = TD_DISABLED}; }
void td_raise(td_gate_t *g, int reason) {
    if (g->mode != TD_FAULTED) g->reason = reason;
    g->mode = TD_FAULTED;
    g->action = 0.0f;
}
void td_stop(td_gate_t *g) {
    if (g->mode != TD_FAULTED) td_init(g);
}
bool td_reset(td_gate_t *g, bool key_off, bool power_feedback_off) {
    if (!key_off || !power_feedback_off || g->mode == TD_ARMED) return false;
    td_init(g);
    return true;
}
static int input_error(const td_input_t *i) {
    /* Commissioning envelope, NOT validated operating limits. */
    const float lim[8] = {0.10f,0.20f,0.20f,0.20f,0.25f,4.0f,4.0f,4.0f};
    if (!i->bench_commissioned || !i->key_on || !i->feedback_ok || !i->calibrated)
        return TD_INTERLOCK;
    if (!i->encoder_ok) return TD_ENCODER;
    if (!i->driver_ok) return TD_DRIVER;
    if (i->dt_us < 500 || i->dt_us > 2500) return TD_TIMING;
    for (unsigned j=0; j<8; ++j)
        if (!isfinite(i->obs[j]) || fabsf(i->obs[j]) >= lim[j]) return TD_ENVELOPE;
    float tilt=0.0f, rate=0.0f;
    for (unsigned j=1; j<=3; ++j) {
        tilt += i->obs[j];
        rate += i->obs[4+j];
        if (fabsf(tilt) >= 0.26f || fabsf(rate) >= 5.0f) return TD_ENVELOPE;
    }
    if (i->command_age_us > 35000 || i->request_permille < -1000 ||
        i->request_permille > 1000) return TD_COMMAND;
    return TD_OK;
}
bool td_arm(td_gate_t *g, const td_input_t *i) {
    if (g->mode != TD_DISARMED || !i->bench_commissioned || i->request_permille != 0)
        return false;
    const int err = input_error(i);
    if (err != TD_OK) { td_raise(g, err); return false; }
    g->mode = TD_ARMED;
    g->reason = TD_OK;
    g->action = 0.0f;
    g->used_sequence = i->command_sequence;
    g->had_command = true;
    return true;
}
td_output_t td_step(td_gate_t *g, const td_input_t *i) {
    if (g->mode != TD_ARMED) return (td_output_t){0};
    const int err = input_error(i);
    if (err != TD_OK) { td_raise(g, err); return (td_output_t){0}; }
    if (g->had_command && i->command_sequence < g->used_sequence) {
        td_raise(g, TD_COMMAND);
        return (td_output_t){0};
    }
    g->used_sequence = i->command_sequence;
    float goal = (float)i->request_permille * 0.001f;
    goal = fmaxf(-0.15f, fminf(0.15f, goal));
    const float delta = (float)i->dt_us * 1e-6f;
    g->action += fmaxf(-delta, fminf(delta, goal-g->action));
    return (td_output_t){.wake=true, .command=g->action};
}

bool td_quad(int32_t *count, uint8_t *prior, uint8_t current) {
    static const int8_t table[16] = {0,+1,-1,0,-1,0,0,+1,+1,0,0,-1,0,-1,+1,0};
    const uint8_t old = *prior;
    if (current > 3 || old > 3) return false;
    *prior = current;
    if ((old ^ current) == 3) return false;
    const int8_t delta=table[(old<<2)|current];
    if ((delta > 0 && *count == INT32_MAX) || (delta < 0 && *count == INT32_MIN))
        return false;
    *count += delta;
    return true;
}
