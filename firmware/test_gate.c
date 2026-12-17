#include "gate_core.h"
#include "pins.h"
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>

static td_input_t ok(void) {
    return (td_input_t){.dt_us=1000,.bench_commissioned=true,.key_on=true,
      .feedback_ok=true,.calibrated=true,.encoder_ok=true,.driver_ok=true};
}
static void disabled(td_output_t out) { assert(!out.wake && out.command==0.f); }
int main(void) {
    td_gate_t g;
    td_input_t i=ok();
    td_init(&g);
    disabled(td_step(&g,&i));
    i.bench_commissioned=false;
    assert(!td_arm(&g,&i));
    disabled(td_step(&g,&i));
    i.bench_commissioned=true;
    assert(td_arm(&g,&i));
    i.request_permille=1000;
    td_output_t out=td_step(&g,&i);
    assert(out.wake && fabsf(out.command-.001f)<1e-8f);
    for (unsigned t=0;t<300;t++) out=td_step(&g,&i);
    assert(out.wake && fabsf(out.command-.15f)<2e-7f);
    i.request_permille=-1000;
    for (unsigned t=0;t<360;t++) out=td_step(&g,&i);
    assert(out.wake && fabsf(out.command+.15f)<2e-7f);
    i.feedback_ok=false;
    disabled(td_step(&g,&i));
    assert(g.mode==TD_FAULTED && g.reason==TD_INTERLOCK);
    i=ok();
    disabled(td_step(&g,&i));
    assert(!td_arm(&g,&i));
    assert(!td_reset(&g,false,true));
    assert(!td_reset(&g,true,false));
    assert(td_reset(&g,true,true) && g.mode==TD_DISARMED);
    disabled(td_step(&g,&i));
    for (unsigned n=0;n<8;n++) {
        i=ok();
        assert(td_arm(&g,&i));
        int fault=TD_OK;
        switch(n) {
        case 0: i.encoder_ok=false; fault=TD_ENCODER; break;
        case 1: i.driver_ok=false; fault=TD_DRIVER; break;
        case 2: i.dt_us=2501; fault=TD_TIMING; break;
        case 3: i.command_age_us=35001; fault=TD_COMMAND; break;
        case 4: i.obs[1]=NAN; fault=TD_ENVELOPE; break;
        case 5: i.obs[1]=i.obs[2]=i.obs[3]=.1f; fault=TD_ENVELOPE; break;
        case 6: i.obs[0]=.1f; fault=TD_ENVELOPE; break;
        case 7: i.request_permille=1001; fault=TD_COMMAND; break;
        }
        disabled(td_step(&g,&i));
        assert(g.mode==TD_FAULTED && g.reason==fault);
        assert(td_reset(&g,true,true));
    }
    i=ok();
    i.command_sequence=9;
    assert(td_arm(&g,&i));
    i.command_sequence=8;
    disabled(td_step(&g,&i));
    assert(g.reason==TD_COMMAND);
    int32_t count=0;
    uint8_t prior=0;
    assert(td_quad(&count,&prior,1));
    assert(td_quad(&count,&prior,3));
    assert(td_quad(&count,&prior,2));
    assert(td_quad(&count,&prior,0));
    assert(count==4);
    assert(td_quad(&count,&prior,2));
    assert(td_quad(&count,&prior,3));
    assert(td_quad(&count,&prior,1));
    assert(td_quad(&count,&prior,0));
    assert(count==0);
    assert(!td_quad(&count,&prior,3));
    count=INT32_MAX;
    prior=0;
    assert(!td_quad(&count,&prior,1));
    assert(ENC_CART_A==2 && ENC_J3_B==9 && MOTOR_PWM==10 && ZERO_REF==17);
    puts("PASS: C gate limits, timeout, latch/reset, clamp/slew, four-edge encoder");
}
