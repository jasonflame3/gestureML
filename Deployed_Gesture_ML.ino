// ============================================================
//  GestureInference.ino
//  ESP32-S3 + MicroTFLite gesture recognition
//  INT8 fully-quantized model — uses MicroTFLite public API only
//  (ModelSetInput / ModelGetOutput handle quant/dequant internally)
// ============================================================

#include <MicroTFLite.h>
#include "model_data.h"
#include <Wire.h>

// ── Pin definitions ──────────────────────────────────────────
#define SDA_pin   8
#define SCL_pin   9

const int buzzerPin = 14;
const int BUTTON   = 6;
const int LED      = 7;
const int MPU_ADDR = 0x68;

void playTone(int freq, int duration = 300) {
  ledcWriteTone(buzzerPin, freq);
  delay(duration);
  ledcWriteTone(buzzerPin, 0);
  delay(50);
}

// ── Model constants ──────────────────────────────────────────
#define NUM_AXES          6
#define NUM_STATS         6
#define NUM_FEATURES      (NUM_AXES * NUM_STATS)  // 36
#define SAMPLE_BUFFER_LEN 300
#define NUM_CLASSES       4

constexpr int kTensorArenaSize = 32 * 1024;
alignas(8) uint8_t tensorArena[kTensorArenaSize];

// ── StandardScaler parameters ────────────────────────────────
const float SCALER_MEAN[NUM_FEATURES] = {
  970.7468619993188f,   8862.530733188867f,  25022.0375f,        -23978.1125f,
  49000.15f,            26801104736.45f,
  6012.411305971609f,   6612.293670633304f,  29495.15f,          -10028.225f,
  39523.375f,           27352398892.1375f,
  7601.456571980145f,   10643.372722834298f, 31900.16875f,       -22633.0125f,
  54533.18125f,         53024030391.0875f,
  66.57486980428189f,   11087.390707160832f, 27688.58125f,       -27255.03125f,
  54943.6125f,          40772979263.14375f,
  142.49335954741485f,  14478.317227995856f, 30315.24375f,       -30923.725f,
  61238.96875f,         66220717226.86875f,
  -44.04330760727347f,  9357.730675737228f,  24439.04375f,       -22215.3625f,
  46654.40625f,         29435755214.18125f
};
const float SCALER_SCALE[NUM_FEATURES] = {
  2832.025898210962f,   2645.550895319048f,  5896.960173351503f,  8496.424751761406f,
  12852.494302274556f,  15457442276.576452f,
  3345.5547388732407f,  2198.719135730961f,  5806.710532005189f,  5218.296163440229f,
  8511.229278686775f,   22340461070.986446f,
  2639.749821202779f,   2926.514131595256f,  2256.333758062719f,  8381.30806914075f,
  9271.499218621468f,   19135427575.885178f,
  1106.6646366190103f,  4357.947907733977f,  6909.417904635562f,  7288.5428597061455f,
  13437.82409701599f,   26522826092.753338f,
  1067.4720363053834f,  4746.141858316223f,  4239.726514981352f,  3609.1994506226706f,
  6261.344175197003f,   45595552151.28441f,
  1202.4773967777562f,  3795.425842324386f,  9313.748650078334f,  9102.213547736274f,
  15938.480011946274f,  20483220307.45742f
};

const char* CLASS_NAMES[NUM_CLASSES] = { "no", "please", "thank you", "yes" };

// ── State machine ────────────────────────────────────────────
enum State { IDLE, WAITING_FOR_RELEASE, CAPTURING, INFERRING };
State state = IDLE;

// ── Sample buffer ────────────────────────────────────────────
struct ImuSample { float ax, ay, az, gx, gy, gz; };
ImuSample sample_buf[SAMPLE_BUFFER_LEN];
int sample_count = 0;

// ── Feature / score buffers (global — off stack) ─────────────
float features[NUM_FEATURES];
float scores[NUM_CLASSES];


// ============================================================
//  Speak result
// ============================================================
void speakResult(int gesture_class) {
  switch (gesture_class) {
    case 0: playTone(500);                              break;  // no
    case 1: playTone(1500);                             break;  // please
    case 2: playTone(1500); playTone(1000);             break;  // thank you
    case 3: playTone(1000);                             break;  // yes
    default:
      playTone(500); delay(200);
      playTone(500); delay(200);
      playTone(500);
      break;
  }
}


// ============================================================
//  IMU read
// ============================================================
struct ImuSample readIMU() {
  ImuSample s = {0, 0, 0, 0, 0, 0};
  uint8_t rawData[14];

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(true) != 0) return s;
  delayMicroseconds(50);
  if (Wire.requestFrom(MPU_ADDR, 14, true) != 14) return s;
  for (int i = 0; i < 14; i++) rawData[i] = Wire.read();

  s.ax = (float)(int16_t)((rawData[0]  << 8) | rawData[1]);
  s.ay = (float)(int16_t)((rawData[2]  << 8) | rawData[3]);
  s.az = (float)(int16_t)((rawData[4]  << 8) | rawData[5]);
  // rawData[6,7] = temperature — skip
  s.gx = (float)(int16_t)((rawData[8]  << 8) | rawData[9]);
  s.gy = (float)(int16_t)((rawData[10] << 8) | rawData[11]);
  s.gz = (float)(int16_t)((rawData[12] << 8) | rawData[13]);
  return s;
}


// ============================================================
//  Feature extraction
// ============================================================
void extractFeatures(const struct ImuSample* buf, int n) {
  auto getVal = [&](int axis, int i) -> float {
    switch (axis) {
      case 0: return buf[i].ax;
      case 1: return buf[i].ay;
      case 2: return buf[i].az;
      case 3: return buf[i].gx;
      case 4: return buf[i].gy;
      case 5: return buf[i].gz;
      default: return 0.0f;
    }
  };

  const char* axisNames[] = {"ax","ay","az","gx","gy","gz"};

  int fi = 0;
  for (int axis = 0; axis < NUM_AXES; axis++) {
    float sum = 0, sum_sq = 0;
    float vmax = getVal(axis, 0);
    float vmin = getVal(axis, 0);
    float energy = 0;

    for (int i = 0; i < n; i++) {
      float v = getVal(axis, i);
      sum    += v;
      sum_sq += v * v;
      if (v > vmax) vmax = v;
      if (v < vmin) vmin = v;
      energy += v * v;
    }

    float mean  = sum / n;
    float var   = (sum_sq / n) - (mean * mean);
    float std_v = sqrtf(var > 0.0f ? var : 0.0f);
    float range = vmax - vmin;

    Serial.printf("  [%s] mean=%.1f std=%.1f max=%.1f min=%.1f range=%.1f energy=%.2e\n",
                  axisNames[axis], mean, std_v, vmax, vmin, range, energy);

    features[fi++] = mean;
    features[fi++] = std_v;
    features[fi++] = vmax;
    features[fi++] = vmin;
    features[fi++] = range;
    features[fi++] = energy;
  }
}


// ============================================================
//  Normalise (StandardScaler) — writes into features[]
// ============================================================
void normalizeFeatures() {
  Serial.println("[NORM] Normalised features:");
  for (int i = 0; i < NUM_FEATURES; i++) {
    features[i] = (features[i] - SCALER_MEAN[i]) / SCALER_SCALE[i];

    if (isnan(features[i]) || isinf(features[i])) {
      Serial.printf("  [WARN] Feature %d is NaN/Inf — clamping to 0\n", i);
      features[i] = 0.0f;
    }
  }
  for (int i = 0; i < NUM_FEATURES; i++) {
    Serial.printf("  f[%02d] = %.4f\n", i, features[i]);
  }
}


// ============================================================
//  Inference
//
//  ModelSetInput(float, index) — accepts normalised float,
//    quantizes to INT8 internally using the tensor's scale/zp.
//  ModelGetOutput(index) — reads INT8, dequantizes to float.
//  No raw TfLiteTensor* access required.
// ============================================================
int runInference() {
  // Sanity-check normalised floats before feeding to model
  for (int i = 0; i < NUM_FEATURES; i++) {
    if (isnan(features[i]) || isinf(features[i])) {
      Serial.printf("[FATAL] Feature %d is nan/inf — aborting inference\n", i);
      return -1;
    }
  }

  // Feed normalised floats — library handles INT8 quantization
  for (int i = 0; i < NUM_FEATURES; i++) {
    if (!ModelSetInput(features[i], i)) {
      Serial.printf("[ERROR] ModelSetInput failed at index %d (value=%.4f)\n", i, features[i]);
      return -1;
    }
  }

  Serial.println("[INF] Invoking model...");
  Serial.flush();

  if (!ModelRunInference()) {
    Serial.println("[ERROR] ModelRunInference returned false");
    return -1;
  }

  Serial.println("[INF] Dequantized outputs:");
  Serial.flush();

  float best_score = -1e9f;
  int   best_class = -1;

  for (int c = 0; c < NUM_CLASSES; c++) {
    scores[c] = ModelGetOutput(c);  // dequantized float from INT8 tensor
    Serial.printf("  [%d] score=%.4f  (%s)\n", c, scores[c], CLASS_NAMES[c]);

    if (scores[c] > best_score) {
      best_score = scores[c];
      best_class = c;
    }
  }

  Serial.printf("[INF] >> Predicted: %s  confidence=%.1f%%\n",
                CLASS_NAMES[best_class], best_score * 100.0f);
  return best_class;
}


// ============================================================
//  Boot self-test
//  Feeds all-zero normalised inputs and prints outputs.
//  Expected (from Colab): ~[0.311, 0.200, 0.251, 0.237]
//
//  Diagnosing bad outputs:
//    All identical floats    → weights not loaded; check model_data.h array name
//    NaN / 0xFFC00000        → model is still float32, re-export as INT8
//    ~[0.31, 0.20, 0.25, 0.24] → 
// ============================================================
void runBootTest() {
  Serial.println("\n[TEST] Boot inference — all-zero normalised input");

  for (int i = 0; i < NUM_FEATURES; i++) {
    if (!ModelSetInput(0.0f, i)) {
      Serial.printf("[FATAL] ModelSetInput failed at %d during boot test\n", i);
      while (true);
    }
  }

  if (!ModelRunInference()) {
    Serial.println("[FATAL] ModelRunInference failed on boot test");
    while (true);
  }

  Serial.println("[TEST] Outputs (dequantized floats):");
  for (int c = 0; c < NUM_CLASSES; c++) {
    float s = ModelGetOutput(c);
    uint32_t hex;
    memcpy(&hex, &s, 4);
    Serial.printf("  [%d] float=%.6f  hex=0x%08X  (%s)\n", c, s, hex, CLASS_NAMES[c]);
  }
}


// ============================================================
//  Setup
// ============================================================
void setup() {
  Serial.begin(115200);
  delay(500);
  ledcAttach(buzzerPin, 2000, 8);

  pinMode(BUTTON, INPUT_PULLUP);
  pinMode(LED, OUTPUT);
  digitalWrite(LED, LOW);

  Wire.begin(SDA_pin, SCL_pin, 400000);

  // ── Wake MPU6050 ─────────────────────────────────────────
  byte err = 1;
  for (int i = 0; i < 5; i++) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x6B);
    Wire.write(0x00);
    err = Wire.endTransmission(true);
    if (err == 0) break;
    delay(50);
  }
  Serial.printf("MPU wake err: %d\n", err);
  delay(100);

  // Clock = gyro X, gyro ±250°/s, accel ±2g, LPF 44 Hz, SR 100 Hz
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x6B); Wire.write(0x01); Wire.endTransmission(true); delay(50);
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x1B); Wire.write(0x00); Wire.endTransmission(true); delay(50);
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x1C); Wire.write(0x00); Wire.endTransmission(true); delay(50);
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x1A); Wire.write(0x03); Wire.endTransmission(true); delay(50);
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x19); Wire.write(0x09); Wire.endTransmission(true); delay(50);

  // WHO_AM_I check
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x75); Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, 1);
  uint8_t whoAmI = Wire.read();
  Serial.printf("WHO_AM_I: 0x%02X %s\n", whoAmI, whoAmI == 0x68 ? "OK" : "ERROR — check wiring");
  if (whoAmI != 0x68) while (true);

  // ── IMU sanity check ──────────────────────────────────────
  Serial.println("--- IMU sanity check (5 raw samples) ---");
  for (int i = 0; i < 5; i++) {
    ImuSample s = readIMU();
    Serial.printf("  ax=%.0f ay=%.0f az=%.0f gx=%.0f gy=%.0f gz=%.0f\n",
                  s.ax, s.ay, s.az, s.gx, s.gy, s.gz);
    delay(10);
  }
  Serial.println("--- End IMU sanity check ---");

  // ── Load model ────────────────────────────────────────────
  if (!ModelInit(model_int8_tflite, tensorArena, kTensorArenaSize)) {
    Serial.println("[FATAL] ModelInit failed — try increasing kTensorArenaSize");
    while (true);
  }

  ModelPrintMetadata();
  ModelPrintTensorInfo();
  ModelPrintInputTensorDimensions();
  ModelPrintOutputTensorDimensions();

  // ── Boot self-test ────────────────────────────────────────
  runBootTest();

  Serial.printf("\n[MEM] Free heap: %u bytes\n", ESP.getFreeHeap());
  Serial.println("\nReady — press button to capture gesture");
  playTone(1000, 100);
}


// ============================================================
//  Loop
// ============================================================
void loop() {
  bool buttonPressed = (digitalRead(BUTTON) == LOW);

  switch (state) {

    // ── IDLE ─────────────────────────────────────────────────
    case IDLE:
      digitalWrite(LED, LOW);
      if (buttonPressed) {
        Serial.println("\n[STATE] IDLE -> CAPTURING");
        sample_count = 0;
        state = CAPTURING;
        digitalWrite(LED, HIGH);
      }
      break;

    // ── CAPTURING ────────────────────────────────────────────
    case CAPTURING: {
      unsigned long sampleStart = millis();

      sample_buf[sample_count++] = readIMU();

      if (sample_count % 50 == 0) {
        Serial.printf("[CAP] %d / %d samples\n", sample_count, SAMPLE_BUFFER_LEN);
      }

      if (sample_count >= SAMPLE_BUFFER_LEN) {
        Serial.printf("[CAP] Complete — %d samples captured\n", sample_count);
        state = INFERRING;
        break;
      }

      // Pace to 100 Hz accounting for IMU read time
      int elapsed   = (int)(millis() - sampleStart);
      int remaining = 10 - elapsed;
      if (remaining > 0) delay(remaining);
      break;
    }

    // ── INFERRING ────────────────────────────────────────────
    case INFERRING: {
      Serial.println("[STATE] CAPTURING -> INFERRING");
      Serial.printf("[DBG]  First sample: ax=%.0f ay=%.0f az=%.0f gx=%.0f gy=%.0f gz=%.0f\n",
                    sample_buf[0].ax, sample_buf[0].ay, sample_buf[0].az,
                    sample_buf[0].gx, sample_buf[0].gy, sample_buf[0].gz);

      extractFeatures(sample_buf, sample_count);  // → features[] raw
      normalizeFeatures();                         // → features[] z-scored
      int result = runInference();                 // → feeds model, reads scores

      digitalWrite(LED, LOW);
      speakResult(result);

      state = WAITING_FOR_RELEASE;
      Serial.println("[STATE] -> WAITING_FOR_RELEASE");
      break;
    }

    // ── WAITING_FOR_RELEASE ──────────────────────────────────
    case WAITING_FOR_RELEASE:
      if (!buttonPressed) {
        delay(50);
        state = IDLE;
        Serial.println("[STATE] -> IDLE, ready for next gesture");
      }
      break;
  }
}
