#include <Wire.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

// BLE UUIDs
#define SERVICE_UUID        "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
#define CHARACTERISTIC_UUID "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"

// I2C pins
#define SDA_pin 8
#define SCL_pin 9

const int MPU_ADDR = 0x68; // Default MPU6050 address
const int Button = 6;
const int LED = 7;
const int rec_sec = 3;

volatile bool buttonPressed = false;
volatile bool recordingWindowActive = false; // true only during the 3-second window
unsigned long recordingStartTime = 0;        // timestamp of button press
portMUX_TYPE mux = portMUX_INITIALIZER_UNLOCKED;

// IMU data
int16_t ax, ay, az, gx, gy, gz;

// BLE objects
BLEServer* pServer = nullptr;
BLECharacteristic* pTxCharacteristic = nullptr;
bool deviceConnected = false;

// FreeRTOS queue for IMU samples
QueueHandle_t imuQueue;

// BLE callbacks
class ServerCallbacks: public BLEServerCallbacks {
  void onConnect(BLEServer* pServer) { deviceConnected = true; }
  void onDisconnect(BLEServer* pServer) { deviceConnected = false; }
};

void readMPU() {
    uint8_t rawData[14];

    // STEP 1: Set register pointer (WITH STOP)
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(0x3B);
    if (Wire.endTransmission(true) != 0) {   // <-- IMPORTANT: true, not false
        return;
    }

    // Small delay to let MPU latch address
    delayMicroseconds(50);

    // STEP 2: Request data
    int bytesRead = Wire.requestFrom(MPU_ADDR, 14, true);

    if (bytesRead != 14) {
        return;
    }

    for (int i = 0; i < 14; i++) {
        rawData[i] = Wire.read();
    }

    ax = (rawData[0] << 8) | rawData[1];
    ay = (rawData[2] << 8) | rawData[3];
    az = (rawData[4] << 8) | rawData[5];
    gx = (rawData[8] << 8) | rawData[9];
    gy = (rawData[10] << 8) | rawData[11];
    gz = (rawData[12] << 8) | rawData[13];
}

// FreeRTOS task: sample MPU at 100 Hz
void mpuTask(void *pvParameters) {
    int16_t data[6];
    TickType_t lastWake = xTaskGetTickCount();
    for (;;) {
        readMPU(); // always read, but queue only if in recording window

        portENTER_CRITICAL(&mux);
        bool active = recordingWindowActive;
        portEXIT_CRITICAL(&mux);

        if (active) {
            data[0] = ax; data[1] = ay; data[2] = az;
            data[3] = gx; data[4] = gy; data[5] = gz;
            xQueueSend(imuQueue, &data, 0);
        }

        // 100 Hz
        vTaskDelayUntil(&lastWake, pdMS_TO_TICKS(10)); // drift-corrected
    }
}

void setup() {
  Serial.begin(115200); // Start serial wire trasnmission
  // Initalize Buttons and Pins
  pinMode(Button, INPUT_PULLUP); 
  pinMode(LED, OUTPUT);
  digitalWrite(LED, HIGH);

  // Initialize BLE
  BLEDevice::init("GestureESP32");
  pServer = BLEDevice::createServer();
  pServer->setCallbacks(new ServerCallbacks());

  BLEService *pService = pServer->createService(SERVICE_UUID);
  pTxCharacteristic = pService->createCharacteristic(
                        CHARACTERISTIC_UUID,
                        BLECharacteristic::PROPERTY_NOTIFY
                      );
  pTxCharacteristic->addDescriptor(new BLE2902());
  pService->start();

  BLEAdvertising *pAdvertising = pServer->getAdvertising();
  pAdvertising->addServiceUUID(SERVICE_UUID);
  pAdvertising->start();
  Serial.println("BLE UART Started, waiting for connection...");

  // Wake MPU6050 with retry
  Wire.begin(SDA_pin,SCL_pin,400000); // start I2C

  // Wake up
  byte err;
  for (int i = 0; i < 5; i++) {
      Wire.beginTransmission(MPU_ADDR);
      Wire.write(0x6B);
      Wire.write(0);
      
      err = Wire.endTransmission(true);
      if (err == 0) break;
      delay(50);
  }
  Serial.print("MPU wake error: ");
  Serial.println(err);
  delay(100);

  // Clock source
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(1);
  Wire.endTransmission(true);
  delay(50);

  // Gyro ±250 deg/s
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x1B);
  Wire.write(0x00);
  Wire.endTransmission(true);
  delay(50);

  // Accel ±2g
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x1C);
  Wire.write(0x00);
  Wire.endTransmission(true);
  delay(50);

  // Low pass filter (~44 Hz)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x1A);
  Wire.write(0x03);
  Wire.endTransmission(true);
  delay(50);

  // Sample rate divider (100 Hz)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x19);
  Wire.write(0x09);
  Wire.endTransmission(true);
  delay(50);

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x75); // WHO_AM_I
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, 1);
  uint8_t whoAmI = Wire.read();
  Serial.println(whoAmI, HEX);
  if (whoAmI != 0x68) {
    Serial.println("ERROR: MPU6050 not found!");
    while(1);  // halt
    }
      
  // Create FreeRTOS queue for 350 IMU samples
  imuQueue = xQueueCreate(350, sizeof(int16_t) * 6);

  // Create MPU task on Core 1
  xTaskCreatePinnedToCore(
    mpuTask,        // Task function
    "MPU Task",     // Name
    4096,           // Stack size
    NULL,           // Parameter
    1,              // Priority
    NULL,           // Task handle
    1               // Core 1
  );
  digitalWrite(LED, LOW);

  vTaskDelay(pdMS_TO_TICKS(20)); // 50 Hz
}

void loop() {
    static bool buttonPreviouslyPressed = false;

    bool buttonPressed = !digitalRead(Button);

    // Detect rising edge (button just pressed)
    if (buttonPressed && !buttonPreviouslyPressed) {
        Serial.println("Button pressed, starting 3-second recording window...");
        portENTER_CRITICAL(&mux);
        recordingWindowActive = true;
        portEXIT_CRITICAL(&mux);
        recordingStartTime = millis();
        digitalWrite(LED, HIGH); // optional: indicate recording window
    }

    buttonPreviouslyPressed = buttonPressed;

    // Stop recording after 3 seconds
    if (recordingWindowActive && (millis() - recordingStartTime >= (1000*rec_sec))) {
        portENTER_CRITICAL(&mux);
        recordingWindowActive = false;
        portEXIT_CRITICAL(&mux);
        digitalWrite(LED, LOW); // turn off indicator
        Serial.println("Recording window ended.");
    }

    // Send queued data over BLE if device is connected
    if (deviceConnected && !recordingWindowActive && uxQueueMessagesWaiting(imuQueue)) {
        pTxCharacteristic->setValue("START\n");
        pTxCharacteristic->notify();

        int16_t data[6];
        while (uxQueueMessagesWaiting(imuQueue)) {
            if (xQueueReceive(imuQueue, &data, 0)) {
                char buffer[100];
                snprintf(buffer, sizeof(buffer), "%d,%d,%d,%d,%d,%d\n",
                         data[0], data[1], data[2], data[3], data[4], data[5]);
                Serial.print(buffer); // optional USB logging
                pTxCharacteristic->setValue(buffer);
                pTxCharacteristic->notify();
                vTaskDelay(pdMS_TO_TICKS(5));
            }
        }

        pTxCharacteristic->setValue("END\n");
        pTxCharacteristic->notify();
    }
}