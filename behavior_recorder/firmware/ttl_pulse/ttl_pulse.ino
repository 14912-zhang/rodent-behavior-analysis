// Behavior Recorder & Analyzer - TTL controller
// ----------------------------------------------
// Listens for newline-terminated ASCII commands over USB serial and drives
// two digital outputs:
//
//   D8  - recording start/stop boundary pulse (PULSE_MS wide)
//   D9  - NOR exploration level (HIGH while the mouse explores, else LOW)
//
// Protocol (terminated by '\n'; bytes 0x0A / 0x0D are trimmed):
//   P8   -> pulse D8 HIGH for PULSE_MS ms
//   P9   -> pulse D9 HIGH for PULSE_MS ms
//   H8/L8-> set D8 HIGH / LOW
//   H9/L9-> set D9 HIGH / LOW
//
// Serial baud must match the app's "Arduino baud" setting (default 115200).
// Upload via the Arduino IDE: Tools -> Port -> your board, then Sketch ->
// Upload.

const int PIN_RECORD = 8;   // D8 - recording boundary pulse
const int PIN_EXPLORE = 9;  // D9 - NOR exploration level

const unsigned long PULSE_MS = 10;  // width of the D8/D9 pulse

void setup() {
  pinMode(PIN_RECORD, OUTPUT);
  digitalWrite(PIN_RECORD, LOW);
  pinMode(PIN_EXPLORE, OUTPUT);
  digitalWrite(PIN_EXPLORE, LOW);
  Serial.begin(115200);
}

void pulsePin(int pin) {
  digitalWrite(pin, HIGH);
  delay(PULSE_MS);
  digitalWrite(pin, LOW);
}

void loop() {
  if (!Serial.available()) {
    return;
  }
  String cmd = Serial.readStringUntil('\n');
  cmd.trim();  // strips \r so Windows-style line endings work too

  if (cmd == "P8") {
    pulsePin(PIN_RECORD);
  } else if (cmd == "P9") {
    pulsePin(PIN_EXPLORE);
  } else if (cmd == "H8") {
    digitalWrite(PIN_RECORD, HIGH);
  } else if (cmd == "L8") {
    digitalWrite(PIN_RECORD, LOW);
  } else if (cmd == "H9") {
    digitalWrite(PIN_EXPLORE, HIGH);
  } else if (cmd == "L9") {
    digitalWrite(PIN_EXPLORE, LOW);
  }
}