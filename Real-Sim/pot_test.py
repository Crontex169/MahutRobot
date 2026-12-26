# Pot ölçüm testi (MicroPython, ESP32-S3): servoyu -90..+90 derece adım adım döndürür,
# her adımda iç pot değerini GPIO1'den okur, seri porta CSV basar.
# Çalıştırma (karta kaydetmeden):  ~/.venvs/pio/bin/mpremote run pot_test.py
import time
from machine import ADC, PWM, Pin

SERVO_PIN = 13
POT_PIN = 1
# shortcut: FT5330M için varsayılan 500-2500 us = 180 derece; datasheet farklıysa değiştir
US_MIN, US_MAX = 500, 2500
STEP_DEG = 10
SETTLE_S = 0.6      # servo yerine otursun
SAMPLES = 16        # ADC gürültüsü için ortalama
SAT_RAW = 65000     # ADC tavanı: pot voltajı ölçüm aralığını aşıyor (ölçülen uçlar 0.30-3.06 V)

servo = PWM(Pin(SERVO_PIN), freq=50)
adc = ADC(Pin(POT_PIN), atten=ADC.ATTN_11DB)  # ~0-3.1 V ölçer


def set_angle(deg):  # deg: -90..+90
    us = US_MIN + (deg + 90) * (US_MAX - US_MIN) / 180
    servo.duty_ns(int(us * 1000))


def read_pot():
    raw = mv = 0
    for _ in range(SAMPLES):
        raw += adc.read_u16()
        mv += adc.read_uv() // 1000
    return raw // SAMPLES, mv // SAMPLES


angles = list(range(-90, 91, STEP_DEG))
angles += angles[-2::-1]  # geri dönüş: histerezisi görmek için

print("komut_deg,raw_u16,mv")
try:
    for deg in angles:
        set_angle(deg)
        time.sleep(SETTLE_S)
        raw, mv = read_pot()
        print("{},{},{}".format(deg, raw, mv))
        if raw >= SAT_RAW:
            print("DUR: ADC tavanda, pot voltajı ölçüm aralığını aşıyor")
            break
finally:
    set_angle(0)
    time.sleep(SETTLE_S)
    servo.deinit()  # sinyali kes, servo serbest kalsın
