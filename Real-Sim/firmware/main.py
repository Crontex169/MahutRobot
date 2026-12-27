# MahutKol ESP32-S3 firmware (MicroPython): servo PWM'lerini sürer, potları okur, USB seri üzerinden metin protokolü.
#
# Kanal sayısı n = len(SERVO_PINS): kol eklemleri sırayla, en sonda kıskaç. Eklem sayısı değişince
# SERVO_PINS ve POT_MAP birlikte güncellenir.
# Protokol (her komut bir satır, her cevap bir satır):
#   W u0 .. u(n-1)   -> servolara darbe genişliği (us) yaz. Cevap: "OK"
#   R                -> potları oku. Cevap: "S m0 .. m(n-1)" (mV, okunamayan kanal -1)
#   P                -> yazılı darbeler. Cevap: "P u0 .. u(n-1)" (us, sinyali kesik kanal -1)
#   D                -> PWM sinyallerini kes (servolar serbest). Cevap: "OK"
#   I                -> kimlik. Cevap: "MAHUT 2" (1: P komutu olmayan sürüm)
# Hatalı komut: "ERR <açıklama>"
#
# Karta yükleme:  ~/.venvs/pio/bin/mpremote cp firmware/main.py :main.py + reset
import sys
import time
from machine import ADC, I2C, PWM, Pin

SERVO_PINS = (13, 14, 15, 16, 17, 18)  # joint0..joint4, gripper
US_LIMITS = (500, 2500)
I2C_SDA, I2C_SCL = 2, 42
# Her eklemin potu nereden okunur: ("ads", adres, kanal) | ("gpio", pin) | None
# shortcut: joint0 şimdilik GPIO1'de (ADS1115'ler gelmeden test için); ADS bağlanınca ("ads", 0x48, 0) yap
POT_MAP = (
    ("gpio", 1),
    ("ads", 0x48, 1),
    ("ads", 0x48, 2),
    ("ads", 0x49, 0),
    ("ads", 0x49, 1),
    ("ads", 0x49, 2),
)

# ADS1115: tek atış, PGA ±4.096 V (1 LSB = 0.125 mV), 860 SPS, karşılaştırıcı kapalı
_ADS_BASE = (1 << 15) | (1 << 9) | (1 << 8) | (7 << 5) | 3

i2c = I2C(0, sda=Pin(I2C_SDA), scl=Pin(I2C_SCL), freq=400000)
ads_present = set(i2c.scan())
adcs = {}
for src in POT_MAP:
    if src and src[0] == "gpio":
        adcs[src[1]] = ADC(Pin(src[1]), atten=ADC.ATTN_11DB)

servos = [None] * len(SERVO_PINS)  # ilk W gelene kadar sinyal yok: açılışta kol sıçramasın
pulses = [-1] * len(SERVO_PINS)  # us; bilgisayar yeniden bağlanınca kolun nerede tutulduğunu buradan öğrenir


def read_ads(addr, ch):
    cfg = _ADS_BASE | ((4 + ch) << 12)  # MUX: AINch - GND
    i2c.writeto_mem(addr, 1, bytes((cfg >> 8, cfg & 0xFF)))
    time.sleep_us(1300)  # 860 SPS dönüşüm süresi ~1.2 ms
    b = i2c.readfrom_mem(addr, 0, 2)
    raw = (b[0] << 8) | b[1]
    if raw & 0x8000:
        raw -= 1 << 16
    return raw // 8  # 0.125 mV/LSB -> mV


def read_pot(src):
    if src is None:
        return -1
    try:
        if src[0] == "gpio":
            a = adcs[src[1]]
            return sum(a.read_uv() for _ in range(8)) // 8000
        if src[1] in ads_present:
            return read_ads(src[1], src[2])
    except OSError:
        pass
    return -1


def handle(line):
    p = line.split()
    if not p:
        return None
    c = p[0]
    if c == "R":
        return "S " + " ".join(str(read_pot(s)) for s in POT_MAP)
    if c == "W":
        if len(p) != 1 + len(SERVO_PINS):
            return "ERR W %d deger ister" % len(SERVO_PINS)
        us = [int(x) for x in p[1:]]
        for i, u in enumerate(us):
            u = min(max(u, US_LIMITS[0]), US_LIMITS[1])
            if servos[i] is None:
                servos[i] = PWM(Pin(SERVO_PINS[i]), freq=50, duty_ns=u * 1000)
            else:
                servos[i].duty_ns(u * 1000)
            pulses[i] = u
        return "OK"
    if c == "D":
        for i, s in enumerate(servos):
            if s is not None:
                s.deinit()
                servos[i] = None
                pulses[i] = -1
        return "OK"
    if c == "P":
        return "P " + " ".join(str(u) for u in pulses)
    if c == "I":
        return "MAHUT 2"
    return "ERR bilinmeyen komut"


while True:
    line = sys.stdin.readline()
    try:
        out = handle(line)
    except ValueError:
        out = "ERR sayi bekleniyor"
    if out is not None:
        sys.stdout.write(out + "\n")
