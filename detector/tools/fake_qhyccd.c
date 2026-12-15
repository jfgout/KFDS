/* SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Jean-Francois Gout
 *
 * A stand-in for QHY's libqhyccd, for testing qhy_camera.py without a camera.
 * Same C signatures as qhyccd.h for the functions KFDS uses. One mono camera
 * "QHY174M-fake0001" (1920x1200, 12-bit ADC delivered MSB-aligned in 16-bit,
 * as real QHY cameras do), live video at the exposure rate. Pixel values are
 * predictable from sensor coordinates and the frame number, so tests can check
 * the ROI and binning. Every call is logged for order checks (fake_qhy_log).
 * With fake_qhy_set("gps", 1) (or FAKE_QHY_GPS=<state> in the environment) it is a QHY174M-GPS: CAM_GPS is available and,
 * once enabled, every frame starts with the 44-byte GPS header (INDI's layout).
 *
 *   cc -shared -fPIC -O2 -o libqhyccd_fake.so fake_qhyccd.c
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h>

#define OK 0u
#define ERR 0xFFFFFFFFu
#define SW 1920
#define SH 1200

enum { GAIN = 6, OFFSET = 7, EXPOSURE = 8, USBTRAFFIC = 12, CURTEMP = 14, CURPWM = 15, MANULPWM = 16,
       COOLER = 18, CAM_COLOR = 20, BIN1 = 21, BIN2 = 22, BITS8 = 34, BITS16 = 35, GPS = 36,
       DEF_GAIN = 53, DEF_OFFSET = 54, ACTUAL_BITS = 55, LIVEMODE = 58 };

static struct {
    int initialized, scanned, open, stream_mode, inited, live;
    double gain, offset, exposure, usbtraffic, target, pwm_manual;
    int cooling;
    double temp;
    unsigned bits, bin, x, y, w, h;
    double last_frame;
    uint32_t frame_no;
    int stale_frames;          /* frames of the previous size still to deliver after BeginLive */
    unsigned prev_w, prev_h, prev_bits;
    int color;                 /* 0 mono; 4 = RGGB */
    int gps, gps_on, gps_state;   /* has GPS; header enabled; state nibble (3 = locked) */
    double gps_t0, gps_base;      /* monotonic start, GPS seconds since JD 2450000.5 at t0 */
} cam;

static char logbuf[65536];
static size_t loglen;

static void logc(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
#include <stdarg.h>
static void logc(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    if (loglen < sizeof logbuf - 128) {
        int n = vsnprintf(logbuf + loglen, sizeof logbuf - loglen, fmt, ap);
        if (n > 0) loglen += (size_t)n;
        logbuf[loglen++] = '\n';
        logbuf[loglen] = 0;
    }
    va_end(ap);
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* --- test hooks ------------------------------------------------------------ */
const char *fake_qhy_log(void) { return logbuf; }
void fake_qhy_reset(void)
{
    memset(&cam, 0, sizeof cam);
    loglen = 0;
    logbuf[0] = 0;
}
void fake_qhy_set(const char *key, int value)
{
    if (!strcmp(key, "stale_frames")) cam.stale_frames = value;
    else if (!strcmp(key, "color")) cam.color = value;
    else if (!strcmp(key, "gps")) { cam.gps = value; cam.gps_state = 3; }
    else if (!strcmp(key, "gps_state")) cam.gps_state = value;
}
uint32_t fake_qhy_frame_no(void) { return cam.frame_no; }

/* GPS seconds since JD 2450000.5 (1995-10-10T00:00Z): the PC's real-time clock, set at the first BeginLive */
#define FAKE_PPS 10000123u      /* the crystal runs 12.3 ppm fast: the PPS count corrects it */
double fake_qhy_gps_now(void) { return cam.gps_base + (now_s() - cam.gps_t0); }

static void put_be(uint8_t *p, uint32_t v, int n)
{
    for (int i = n - 1; i >= 0; i--) { p[i] = (uint8_t)(v & 0xFF); v >>= 8; }
}

static void put_time(uint8_t *p, double t)   /* flag byte written separately; 4 s + 3 count bytes */
{
    uint32_t sec = (uint32_t)t;
    uint32_t count = (uint32_t)((t - sec) * FAKE_PPS);
    put_be(p, sec, 4);
    put_be(p + 4, count, 3);
}

static void write_gps_header(uint8_t *d, uint32_t n, double start, double end, double now, uint32_t w, uint32_t h)
{
    put_be(d, n, 4);
    d[4] = 0;
    put_be(d + 5, w, 2);
    put_be(d + 7, h, 2);
    put_be(d + 9, 332702400u, 4);                 /* 33 deg 27.024' N  -> 33.4504 */
    put_be(d + 13, 1088492180u, 4);               /* 88 deg 49.218' W  -> -88.8203 */
    d[17] = 0x01; put_time(d + 18, start);
    d[25] = 0x02; put_time(d + 26, end);
    d[33] = (uint8_t)((cam.gps_state & 0x0F) << 4); put_time(d + 34, now);
    put_be(d + 41, FAKE_PPS, 3);
}

/* --- the SDK ----------------------------------------------------------------- */
uint32_t InitQHYCCDResource(void)
{
    logc("InitQHYCCDResource");
    cam.initialized = 1;
    if (getenv("FAKE_QHY_GPS")) { cam.gps = 1; cam.gps_state = atoi(getenv("FAKE_QHY_GPS")); }
    return OK;
}
uint32_t ReleaseQHYCCDResource(void) { logc("ReleaseQHYCCDResource"); cam.initialized = 0; return OK; }
void EnableQHYCCDMessage(bool enable) { (void)enable; }
void SetQHYCCDLogLevel(uint8_t level) { (void)level; }

uint32_t GetQHYCCDSDKVersion(uint32_t *y, uint32_t *m, uint32_t *d, uint32_t *s)
{
    *y = 24; *m = 12; *d = 26; *s = 0;
    return OK;
}

uint32_t ScanQHYCCD(void) { logc("ScanQHYCCD"); cam.scanned = 1; return cam.initialized ? 1 : ERR; }

uint32_t GetQHYCCDId(uint32_t index, char *id)
{
    if (!cam.scanned || index != 0) return ERR;
    strcpy(id, "QHY174M-fake0001");
    return OK;
}

uint32_t GetQHYCCDModel(char *id, char *model)
{
    if (strcmp(id, "QHY174M-fake0001")) return ERR;
    strcpy(model, "QHY174M");
    return OK;
}

void *OpenQHYCCD(char *id)
{
    logc("OpenQHYCCD %s", id);
    if (!cam.scanned || cam.open || strcmp(id, "QHY174M-fake0001")) return NULL;
    cam.open = 1;
    cam.stream_mode = 0;
    cam.inited = 0;
    cam.gain = 0;
    cam.offset = 0;
    cam.exposure = 20000;
    cam.usbtraffic = 30;
    cam.temp = 18.0;
    cam.bits = 16;
    cam.bin = 1;
    cam.w = SW;
    cam.h = SH;
    return &cam;
}

#define HANDLE_OK(h) ((h) == (void *)&cam && cam.open)

uint32_t CloseQHYCCD(void *h)
{
    logc("CloseQHYCCD");
    if (!HANDLE_OK(h)) return ERR;
    cam.open = 0;
    cam.live = 0;
    return OK;
}

uint32_t SetQHYCCDReadMode(void *h, uint32_t mode)
{
    logc("SetQHYCCDReadMode %u", mode);
    return HANDLE_OK(h) && mode < 2 && !cam.inited ? OK : ERR;
}

uint32_t SetQHYCCDStreamMode(void *h, uint8_t mode)
{
    logc("SetQHYCCDStreamMode %u", mode);
    if (!HANDLE_OK(h)) return ERR;
    cam.stream_mode = mode;
    return OK;
}

uint32_t InitQHYCCD(void *h)
{
    logc("InitQHYCCD stream=%d", cam.stream_mode);
    if (!HANDLE_OK(h)) return ERR;
    cam.inited = 1;
    return OK;
}

uint32_t SetQHYCCDDebayerOnOff(void *h, bool on)
{
    logc("SetQHYCCDDebayerOnOff %d", (int)on);
    return HANDLE_OK(h) ? OK : ERR;
}

uint32_t IsQHYCCDControlAvailable(void *h, int id)
{
    if (!HANDLE_OK(h)) return ERR;
    switch (id) {
    case CAM_COLOR: return cam.color ? (uint32_t)cam.color : ERR;
    case GAIN: case OFFSET: case EXPOSURE: case USBTRAFFIC: case CURTEMP: case CURPWM: case MANULPWM:
    case COOLER: case BIN1: case BIN2: case BITS8: case BITS16: case DEF_GAIN: case DEF_OFFSET:
    case ACTUAL_BITS: case LIVEMODE:
        return OK;
    case GPS: return cam.gps ? OK : ERR;
    default:
        return ERR;
    }
}

uint32_t GetQHYCCDParamMinMaxStep(void *h, int id, double *lo, double *hi, double *step)
{
    if (!HANDLE_OK(h)) return ERR;
    *step = 1;
    switch (id) {
    case EXPOSURE: *lo = 1; *hi = 3600e6; return OK;
    case GAIN: *lo = 0; *hi = 511; return OK;
    case OFFSET: *lo = 0; *hi = 255; return OK;
    case COOLER: *lo = -50; *hi = 50; return OK;
    case USBTRAFFIC: *lo = 0; *hi = 255; return OK;
    default: return ERR;
    }
}

uint32_t SetQHYCCDParam(void *h, int id, double v)
{
    logc("SetQHYCCDParam %d %g", id, v);
    if (!HANDLE_OK(h)) return ERR;
    switch (id) {
    case GAIN: if (v < 0 || v > 511) return ERR; cam.gain = v; return OK;
    case OFFSET: cam.offset = v; return OK;
    case EXPOSURE: if (v < 1) return ERR; cam.exposure = v; return OK;
    case USBTRAFFIC: cam.usbtraffic = v; return OK;
    case COOLER: cam.target = v; cam.cooling = 1; return OK;
    case MANULPWM: cam.pwm_manual = v; cam.cooling = 0; return OK;
    case GPS: if (!cam.gps) return ERR; cam.gps_on = v != 0; return OK;
    default: return ERR;
    }
}

double GetQHYCCDParam(void *h, int id)
{
    if (!HANDLE_OK(h)) return (double)ERR;
    switch (id) {
    case GAIN: return cam.gain;
    case OFFSET: return cam.offset;
    case EXPOSURE: return cam.exposure;
    case USBTRAFFIC: return cam.usbtraffic;
    case CURTEMP:
        if (cam.cooling) cam.temp += (cam.target - cam.temp) * 0.5;
        return cam.temp;
    case CURPWM: return cam.cooling ? 128.0 : cam.pwm_manual;
    case DEF_GAIN: return 120;
    case DEF_OFFSET: return 30;
    case ACTUAL_BITS: return 12;
    default: return (double)ERR;
    }
}

uint32_t GetQHYCCDChipInfo(void *h, double *cw, double *ch, uint32_t *iw, uint32_t *ih, double *pw, double *ph,
                           uint32_t *bpp)
{
    if (!HANDLE_OK(h) || !cam.inited) return ERR;
    *cw = 11.25; *ch = 7.03; *iw = SW; *ih = SH; *pw = 5.86; *ph = 5.86; *bpp = 16;
    return OK;
}

uint32_t SetQHYCCDBitsMode(void *h, uint32_t bits)
{
    logc("SetQHYCCDBitsMode %u live=%d", bits, cam.live);
    if (!HANDLE_OK(h) || cam.live || (bits != 8 && bits != 16)) return ERR;
    cam.prev_bits = cam.bits;
    cam.bits = bits;
    return OK;
}

uint32_t SetQHYCCDBinMode(void *h, uint32_t wb, uint32_t hb)
{
    logc("SetQHYCCDBinMode %u %u live=%d", wb, hb, cam.live);
    if (!HANDLE_OK(h) || cam.live || wb != hb || (wb != 1 && wb != 2)) return ERR;
    cam.bin = wb;
    return OK;
}

uint32_t SetQHYCCDResolution(void *h, uint32_t x, uint32_t y, uint32_t w, uint32_t hh)
{
    logc("SetQHYCCDResolution %u %u %u %u live=%d", x, y, w, hh, cam.live);
    if (!HANDLE_OK(h) || cam.live) return ERR;
    if (w == 0 || hh == 0 || x + w > SW / cam.bin || y + hh > SH / cam.bin) return ERR;
    cam.prev_w = cam.w;
    cam.prev_h = cam.h;
    cam.x = x; cam.y = y; cam.w = w; cam.h = hh;
    return OK;
}

uint32_t GetQHYCCDMemLength(void *h)
{
    return HANDLE_OK(h) ? SW * SH * 2 : ERR;
}

uint32_t BeginQHYCCDLive(void *h)
{
    logc("BeginQHYCCDLive %ux%u bin%u %ubit", cam.w, cam.h, cam.bin, cam.bits);
    if (!HANDLE_OK(h) || cam.stream_mode != 1 || !cam.inited) return ERR;
    cam.live = 1;
    cam.last_frame = now_s();
    if (cam.gps_base == 0) {
        cam.gps_t0 = cam.last_frame;
        struct timespec rt;                     /* the GPS agrees with the PC clock */
        clock_gettime(CLOCK_REALTIME, &rt);
        cam.gps_base = rt.tv_sec + rt.tv_nsec * 1e-9 - (2450000.5 - 2440587.5) * 86400.0;
    }
    return OK;
}

uint32_t StopQHYCCDLive(void *h)
{
    logc("StopQHYCCDLive");
    if (!HANDLE_OK(h)) return ERR;
    cam.live = 0;
    return OK;
}

/* the 12-bit value of binned pixel (bx, by) of the whole binned sensor in frame n */
static uint32_t pixel12(uint32_t bx, uint32_t by, uint32_t n)
{
    return (bx * 3u + by * 5u + n * 7u) % 4096u;
}

uint32_t GetQHYCCDLiveFrame(void *h, uint32_t *w, uint32_t *hh, uint32_t *bpp, uint32_t *ch, uint8_t *data)
{
    if (!HANDLE_OK(h) || !cam.live) return ERR;
    double period = cam.exposure / 1e6;
    if (period < 0.002) period = 0.002;
    double t = now_s();
    if (t - cam.last_frame < period) return ERR;          /* no new frame yet */
    cam.last_frame = t;
    uint32_t fw = cam.w, fh = cam.h, bits = cam.bits;
    if (cam.stale_frames > 0) {                           /* a frame left over from the old settings */
        cam.stale_frames--;
        fw = cam.prev_w; fh = cam.prev_h; bits = cam.prev_bits ? cam.prev_bits : cam.bits;
    }
    uint32_t n = ++cam.frame_no;
    for (uint32_t r = 0; r < fh; r++)
        for (uint32_t c = 0; c < fw; c++) {
            uint32_t v = pixel12(cam.x + c, cam.y + r, n);
            if (bits == 16) {
                uint16_t v16 = (uint16_t)(v << 4);        /* MSB-aligned, little-endian */
                data[(r * fw + c) * 2] = (uint8_t)(v16 & 0xFF);
                data[(r * fw + c) * 2 + 1] = (uint8_t)(v16 >> 8);
            } else {
                data[r * fw + c] = (uint8_t)(v >> 4);
            }
        }
    if (cam.gps && cam.gps_on && fw * fh * bits / 8 >= 44) {
        double end = cam.gps_base + (t - cam.gps_t0) - 0.0005;      /* read out 0.5 ms after the end */
        write_gps_header(data, n, end - cam.exposure / 1e6, end, end + 0.0003, fw, fh);
    }
    *w = fw; *hh = fh; *bpp = bits; *ch = 1;
    return OK;
}
