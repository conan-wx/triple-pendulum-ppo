#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "pico/stdlib.h"
#include "hardware/gpio.h"
#include "hardware/pwm.h"
#include "hardware/sync.h"
#include "hardware/watchdog.h"
#include "gate_core.h"
#include "calibration.h"
#include "pins.h"

enum { PWM_WRAP=6249, CONTROL_US=1000, WAKE_US=2000 };
enum { REQ_NONE, REQ_CAL, REQ_ARM, REQ_STOP, REQ_RESET };
static const uint encoder_a[4] = {ENC_CART_A, ENC_J1_A, ENC_J2_A, ENC_J3_A};
static int32_t counts[4], zeros[4], previous[4];
static uint8_t prev_ab[4];
static bool encoder_ok=true, calibrated=false, have_previous=false;
static td_gate_t gate;
static uint64_t last_tick, wake_at, last_pulse;
static uint pwm_slice, pwm_channel;
static bool awake=false, phase=false, pulse=false;
static bool change_pending=false, queued_phase=false;
static float state[8];
static struct {
    uint64_t stamp;
    uint32_t sequence;
    int target, event;
    bool seen, bad;
} mailbox;

static bool high(uint32_t bits, uint pin) { return ((bits >> pin) & 1u) != 0; }
static void low_output(uint pin) {
    gpio_init(pin);
    gpio_put(pin, false);
    gpio_set_dir(pin, GPIO_OUT);
}
static void contact_input(uint pin) {
    gpio_init(pin);
    gpio_set_dir(pin, GPIO_IN);
    gpio_pull_down(pin);
}
static uint8_t ab(uint32_t bits, uint base) {
    return (uint8_t)(((bits >> base)&1u)*2u + ((bits >> (base+1u))&1u));
}

static void encoder_irq(uint gpio, uint32_t events) {
    if (gpio < encoder_a[0] || gpio > ENC_J3_B) return;
    const unsigned index=(gpio-encoder_a[0])/2u;
    const uint32_t both=GPIO_IRQ_EDGE_RISE|GPIO_IRQ_EDGE_FALL;
    if ((events&both)==both || !td_quad(&counts[index],&prev_ab[index],
                                      ab(gpio_get_all(),encoder_a[index]))) {
        encoder_ok=false;
    }
}

static void stop_driver(void) {
    gpio_put(MOTOR_SLEEP,false);
    pwm_set_chan_level(pwm_slice,pwm_channel,0);
    change_pending=false;
    awake=false;
    wake_at=0;
}
static void drive(td_output_t out, uint64_t now) {
    if (!(TD_BENCH_JOG && TD_VERIFIED_CALIBRATION) || !out.wake) { stop_driver(); return; }
    if (!awake) {
        pwm_set_chan_level(pwm_slice,pwm_channel,0);
        gpio_put(MOTOR_SLEEP,true);
        awake=true;
        wake_at=now;
        return;
    }
    if (now-wake_at<WAKE_US || out.command==0.0f) {
        pwm_set_chan_level(pwm_slice,pwm_channel,0);
        return;
    }
    const bool wanted=out.command>0.0f ? TD_POSITIVE_PHASE : !TD_POSITIVE_PHASE;
    if (wanted!=phase) {
        // PWM compare is double-buffered: zero for a whole control tick first.
        pwm_set_chan_level(pwm_slice,pwm_channel,0);
        if (change_pending && queued_phase==wanted) {
            phase=wanted;
            gpio_put(MOTOR_PHASE,phase);
            change_pending=false;
        } else {
            change_pending=true;
            queued_phase=wanted;
        }
        return;
    }
    change_pending=false;
    pwm_set_chan_level(pwm_slice,pwm_channel,(uint16_t)(fabsf(out.command)*(float)PWM_WRAP));
}

static bool tick(repeating_timer_t *timer) {
    (void)timer;
    const uint64_t now=time_us_64();
    const uint64_t elapsed=last_tick ? now-last_tick : CONTROL_US;
    last_tick=now;
    const uint32_t pins=gpio_get_all();
    const bool key=high(pins,KEY_ARM), feedback=high(pins,SAFE_FB);
    const bool stable=elapsed>=500 && elapsed<=2500;
    const float dt=stable ? (float)elapsed*1e-6f : 0.001f;
    const int event=mailbox.event;
    mailbox.event=REQ_NONE;
    if (mailbox.bad && gate.mode==TD_ARMED) td_raise(&gate,TD_COMMAND);
    mailbox.bad=false;
    if (event==REQ_STOP) td_stop(&gate);
    if (event==REQ_RESET && td_reset(&gate,!key,!feedback)) {
        calibrated=false;
        mailbox.seen=false;
    }
    if (event==REQ_CAL && gate.mode==TD_DISARMED && !key && !feedback &&
        high(pins,ZERO_REF) && encoder_ok && stable) {
        bool stationary=have_previous;
        for (unsigned j=0;j<4;j++) if (previous[j]!=counts[j]) stationary=false;
        if (stationary) {
            for (unsigned j=0;j<4;j++) zeros[j]=counts[j];
            calibrated=true;
        }
    }

    td_input_t in={
        .dt_us=(uint32_t)(stable ? elapsed : UINT32_MAX),
        .command_age_us=(mailbox.seen && now-mailbox.stamp<=35000)
                       ? (uint32_t)(now-mailbox.stamp) : UINT32_MAX,
        .command_sequence=mailbox.sequence,
        .request_permille=mailbox.target,
        .bench_commissioned=TD_BENCH_JOG && TD_VERIFIED_CALIBRATION,
        .key_on=key, .feedback_ok=feedback, .calibrated=calibrated,
        .encoder_ok=encoder_ok,
        .driver_ok=!awake || now-wake_at<WAKE_US || high(pins,MOTOR_FAULT_N)
    };
    for (unsigned j=0;j<4;j++) {
        const float scale=td_scale[j]*(float)td_encoder_sign[j];
        const float p=(float)((int64_t)counts[j]-zeros[j])*scale;
        const float v=have_previous ? (float)((int64_t)counts[j]-previous[j])*scale/dt : 0.0f;
        state[j]=p;
        state[4+j]+=dt/(dt+0.02f)*(v-state[4+j]);
        in.obs[j]=state[j];
        in.obs[4+j]=state[4+j];
        previous[j]=counts[j];
    }
    have_previous=true;

    if (event==REQ_ARM) {
        if (gate.mode==TD_ARMED) td_raise(&gate,TD_COMMAND);
        else (void)td_arm(&gate,&in);
        stop_driver(); // Arming itself never raises SLEEP.
    } else {
        drive(td_step(&gate,&in),now);
    }
    if (!(TD_BENCH_JOG && TD_VERIFIED_CALIBRATION) || !stable || !encoder_ok || gate.mode==TD_FAULTED) {
        pulse=false;
    } else if (now-last_pulse>=5000) {
        last_pulse=now;
        pulse=!pulse;
    }
    gpio_put(HEARTBEAT,pulse);
    watchdog_update();
    return true;
}

static bool decimal(const char **sp, uint32_t max, uint32_t *result) {
    const char *s=*sp;
    uint32_t v=0;
    if (*s<'0' || *s>'9') return false;
    while (*s>='0' && *s<='9') {
        const uint32_t n=(uint32_t)(*s++-'0');
        if (v>(max-n)/10u) return false;
        v=10u*v+n;
    }
    *sp=s;
    *result=v;
    return true;
}
static void line(const char *s) {
    const uint32_t irq=save_and_disable_interrupts();
    if (strcmp(s,"STOP")==0) mailbox.event=REQ_STOP;
    else if (mailbox.event==REQ_STOP) { /* STOP stays pending. */ }
    else if (strcmp(s,"RESET")==0) mailbox.event=REQ_RESET;
    else if (strcmp(s,"ZERO")==0) mailbox.event=REQ_CAL;
    else if (strcmp(s,"ARM")==0) mailbox.event=REQ_ARM;
    else if (s[0]=='U' && s[1]==' ') {
        s+=2;
        uint32_t seq=0,v=0;
        bool ok=decimal(&s,UINT32_MAX,&seq) && *s==' ';
        bool neg=false;
        if (ok) {
            ++s;
            if (*s=='-') { neg=true; ++s; }
            ok=decimal(&s,1000,&v) && *s=='\0';
        }
        if (!ok || (mailbox.seen && (mailbox.sequence==UINT32_MAX || seq!=mailbox.sequence+1u)))
            mailbox.bad=true;
        else {
            mailbox.sequence=seq;
            mailbox.target=neg ? -(int)v : (int)v;
            mailbox.stamp=time_us_64();
            mailbox.seen=true;
        }
    } else mailbox.bad=true;
    restore_interrupts(irq);
}
static void poll_usb(void) {
    static char buffer[48];
    static size_t length;
    static bool overflow;
    for (unsigned n=0; n<24; ++n) {
        const int c=getchar_timeout_us(0);
        if (c<0) return;
        if (c=='\r') continue;
        if (c=='\n') {
            buffer[length]='\0';
            if (overflow) line("INVALID");
            else if (length) line(buffer);
            length=0;
            overflow=false;
        } else if (c>=32 && c<=126 && length+1u<sizeof buffer) {
            if (!overflow) buffer[length++]=(char)c;
        } else overflow=true;
    }
}
static void report(void) {
    float s[8];
    uint32_t irq=save_and_disable_interrupts();
    memcpy(s,state,sizeof s);
    const int mode=gate.mode,reason=gate.reason,zero=calibrated,enc=encoder_ok;
    const uint64_t t=last_tick;
    restore_interrupts(irq);
    // Micro-SI integers: um, urad, um/s, urad/s. Clip before integer conversion.
    long y[8];
    for (unsigned j=0;j<8;j++) y[j]=(long)roundf(fmaxf(-2.e9f,fminf(2.e9f,s[j]*1.e6f)));
    printf("%llu,%d,%d,%d,%d,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld\n",(unsigned long long)t,
           mode,reason,zero,enc,y[0],y[1],y[2],y[3],y[4],y[5],y[6],y[7]);
}

int main(void) {
    low_output(MOTOR_SLEEP); low_output(MOTOR_PHASE); low_output(MOTOR_PWM);
    low_output(HEARTBEAT);
    gpio_init(MOTOR_FAULT_N);
    gpio_set_dir(MOTOR_FAULT_N,GPIO_IN);
    gpio_pull_up(MOTOR_FAULT_N);
    contact_input(KEY_ARM); contact_input(SAFE_FB); contact_input(ZERO_REF);
    pwm_slice=pwm_gpio_to_slice_num(MOTOR_PWM);
    pwm_channel=pwm_gpio_to_channel(MOTOR_PWM);
    pwm_config cfg=pwm_get_default_config();
    pwm_config_set_wrap(&cfg,PWM_WRAP); // 20 kHz at the stock 125 MHz clk_sys.
    pwm_init(pwm_slice,&cfg,false);
    pwm_set_chan_level(pwm_slice,pwm_channel,0);
    gpio_set_function(MOTOR_PWM,GPIO_FUNC_PWM);
    pwm_set_enabled(pwm_slice,true);
    td_init(&gate);
    for (unsigned pin=ENC_CART_A;pin<=ENC_J3_B;pin++) contact_input(pin);
    const uint32_t pins=gpio_get_all();
    for (unsigned j=0;j<4;j++) prev_ab[j]=ab(pins,encoder_a[j]);
    const uint32_t edges=GPIO_IRQ_EDGE_RISE|GPIO_IRQ_EDGE_FALL;
    gpio_set_irq_enabled_with_callback(ENC_CART_A,edges,true,encoder_irq);
    for (unsigned pin=ENC_CART_A+1;pin<=ENC_J3_B;pin++) gpio_set_irq_enabled(pin,edges,true);
    stdio_init_all();
    static repeating_timer_t timer;
    watchdog_enable(100,false);
    if (!add_repeating_timer_us(-CONTROL_US,tick,NULL,&timer)) {
        stop_driver();
        while (true) tight_loop_contents();
    }
    uint64_t next_report=0;
    while (true) {
        poll_usb();
        const uint64_t now=time_us_64();
        if (now>=next_report) {
            report();
            next_report=now+50000;
        }
        sleep_us(200);
    }
}
