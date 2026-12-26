// KMINI 2.4M on an ESP8266 with 4 MB of flash.
//
// The model file sits in flash at 0x100000 and is read a few hundred bytes at a time.
// UART, 115200 8N1. One request per line:   request|option|option...
// Answer, one JSON object per line:
//   {"best":0,"act":1,"none":0.03,"probs":[0.96,0.01],"us":812345,"reads":1200,"bytes":1100000,"heap":18000,"stack":2900}
// A line that cannot be scored answers {"error":-3}. "!INFO" repeats the ready line.
#include <Arduino.h>
extern "C" {
#include <user_interface.h>
}
#include "kmini.h"

static constexpr uint32_t base = 0x100000, limit = 0x3fb000;
static constexpr size_t maxLine = 1023;
static union {
    char line[maxLine + 1];
    uint32_t align;
} buf;
static const char *fields[KM_MAX_OPTIONS + 1];
static km_model model;
static bool ready, discardLine;
static size_t used;

static int flashRead(void *, uint32_t offset, void *dst, uint32_t len) {
    static uint32_t count;
    if ((offset & 3) || ((uintptr_t)dst & 3) || (len & 3) || offset > limit - base || len > limit - base - offset) return 1;
    if ((++count & 31U) == 0) optimistic_yield(5000);
    return ESP.flashRead(base + offset, static_cast<uint32_t *>(dst), len) ? 0 : 1;
}

static void tick(void *) { optimistic_yield(5000); }

static void info() {
    Serial.println(ready ? F("KMINI READY") : F("KMINI ERROR"));
}

static void fail(int code) {
    Serial.print(F("{\"error\":"));
    Serial.print(code);
    Serial.println('}');
}

static void run() {
    if (!strcmp(buf.line, "!INFO")) {
        info();
        return;
    }
    if (!ready) {
        fail(KM_ERR_FILE);
        return;
    }
    int n = 0;
    for (char *p = buf.line; *p; p++) {
        if (*p != '|') continue;
        if (n >= KM_MAX_OPTIONS) {
            fail(KM_ERR_INPUT);
            return;
        }
        *p = 0;
        fields[n++] = p + 1;
    }
    km_result r;
    const uint32_t start = micros();
    const int e = km_choose(&model, buf.line, fields, n, &r);
    const uint32_t elapsed = micros() - start;
    if (e) {
        fail(e);
        return;
    }
    Serial.print(F("{\"best\":"));
    Serial.print(r.best);
    Serial.print(F(",\"act\":"));
    Serial.print(r.act);
    Serial.print(F(",\"none\":"));
    Serial.print(r.none, 6);
    Serial.print(F(",\"probs\":["));
    for (int i = 0; i < r.n; i++) {
        if (i) Serial.write(',');
        Serial.print(r.prob[i], 6);
    }
    Serial.print(F("],\"us\":"));
    Serial.print(elapsed);
    Serial.print(F(",\"reads\":"));
    Serial.print(model.reads);
    Serial.print(F(",\"bytes\":"));
    Serial.print(model.bytes);
    Serial.print(F(",\"heap\":"));
    Serial.print(ESP.getFreeHeap());
    Serial.print(F(",\"stack\":"));
    Serial.print(ESP.getFreeContStack());
    Serial.println('}');
}

void setup() {
    Serial.setRxBufferSize(1024);
    Serial.begin(115200, SERIAL_8N1);
    Serial.setDebugOutput(false);
    delay(30);
    // The core leaves Wi-Fi off before setup; make sure of it.
    if (wifi_get_opmode() != 0) wifi_set_opmode_current(0);
    Serial.println();
    Serial.print(F("KMINI-1 cpu="));
    Serial.print(ESP.getCpuFreqMHz());
    Serial.print(F(" flash="));
    Serial.print(ESP.getFlashChipRealSize());
    Serial.print(F(" heap="));
    Serial.print(ESP.getFreeHeap());
    Serial.print(F(" workspace="));
    Serial.println(sizeof model);
    const uint32_t start = millis();
    if (ESP.getFlashChipRealSize() < 4194304) Serial.println(F("ERROR FLASH SIZE"));
    else if (km_open(&model, flashRead, nullptr)) Serial.println(F("ERROR MODEL HEADER"));
    else {
        model.tick = tick;
        if (km_verify(&model)) Serial.println(F("ERROR MODEL CRC"));
        else {
            ready = true;
            Serial.print(F("MODEL OK bytes="));
            Serial.print(model.size);
            Serial.print(F(" threshold="));
            Serial.print(model.threshold, 4);
            Serial.print(F(" check_ms="));
            Serial.println(millis() - start);
        }
    }
    info();
}

void loop() {
    while (Serial.available()) {
        if (Serial.hasOverrun() || Serial.hasRxError()) discardLine = true;
        const int c = Serial.read();
        if (c < 0) break;
        if (c == '\r' || c == '\n') {
            if (discardLine) fail(KM_ERR_INPUT);
            else if (used) {
                buf.line[used] = 0;
                run();
            }
            discardLine = false;
            used = 0;
        } else if (c == 0 || used >= maxLine) discardLine = true;
        else if (!discardLine) buf.line[used++] = static_cast<char>(c);
    }
    delay(1);
}
